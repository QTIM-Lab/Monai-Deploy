#!/usr/bin/env python3
"""Send series from the PACS Orthanc (PACS_URL in .env; practice by default) to a MONAI AE, ONE AT A TIME, waiting for each run to finish.

    python3 LOCAL_SCRIPTS/send.py --patient 1015
    python3 LOCAL_SCRIPTS/send.py --patient 1015 1019 7034 --ae MONAI-DEPLOY --parallel 6
    python3 LOCAL_SCRIPTS/send.py --study 2.16.840.1.114517.10.5.1.2.907063120230821141408
    python3 LOCAL_SCRIPTS/send.py --all --modality OP --skip-done "aireadi-laterality 0.2.0"
    python3 LOCAL_SCRIPTS/send.py --new --modality OP --ae MONAI-DEPLOY --parallel 7 --skip-done "vascx-vessels 0.2.0"

This is the sender side, standing in for a PACS operator pressing "send" in a loop. It only chooses
what to send and when; which AI runs is still decided by the AE (--ae, default LATERALITY) and the
workflow's router.

Why one at a time: overlapping runs of one workflow make the IG delay an export ~30 min (upstream bug),
and the Task Manager would start one GPU container per series at once. So: send a series, wait until
the Workflow Manager has a new run and no run is still in progress, then send the next.

--skip-done "<algorithm> <version>" makes re-runs idempotent: a series is skipped when its study
already holds an SR or SEG whose SeriesDescription starts with "AI <algorithm> <version>" and which
references that series. Laterality: "aireadi-laterality 0.2.0"; VascX: "vascx-vessels 0.2.0"; disc/fovea: "disc-fovea-detection 0.1.0". --modality is only a send-side pre-filter to avoid shipping irrelevant series.

--parallel N (needs the fixed IG/WM: LOCAL_PATCHES/switch.sh fixed) keeps at most N runs of this AE's
workflow(s) in progress: a sliding window, so each time a run finishes the next series is sent. In
progress = this workflow's runs with status Created, plus runs of series just sent that haven't appeared
yet. Other models' runs are not counted, so one sender per model can run at the same time (e.g.
LATERALITY, VESSELS and DISC-FOVEA in three terminals); the default one-at-a-time mode waits for any run.
N is limited by GPU memory: each model's MAPs share one GPU (GPU_<WORKFLOW> in .env, applied by
register.py: here laterality 0, vessels 1, disc/fovea 2); about 7 vessel MAPs fit a 16 GB GPU,
laterality and disc are light (28 fit). With --skip-done, the end-of-run check asks Orthanc which
sent series now have that result and lists the ones without; re-running the same command resends
only those.

--new sends only series that became stable in the PACS since the last --new run (for a hook after each
import, or cron). It reads Orthanc's change log (/changes, StableSeries events) from a bookmark kept in
.md/send_bookmarks.json, one per PACS_URL + --ae + --modality (a run with another filter has its own and
never skips this one's series). The first run of each only sets it to "now" and sends nothing (existing
data is a deliberate --all backfill). The bookmark moves forward after the sends finish; a run that
dies keeps the old bookmark and the next one re-reads (cheap with --skip-done). A second --new while one
runs exits quietly. If a PACS's database is rebuilt from scratch its ids restart at 1: delete its line in
.md/send_bookmarks.json (reset.sh all does this for the practice Orthanc).
"""

import argparse
import fcntl
import json
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import pacs

ORTHANC = pacs.connect()
WM = "http://127.0.0.1:5001"
IG = "http://127.0.0.1:5000"
AI_OUTPUT_MODALITIES = {"SR", "SEG"}  # never send results back in
STATE_DIR = Path(__file__).resolve().parent.parent / ".md"   # gitignored; bookmarks and the --new lock
BOOKMARKS = STATE_DIR / "send_bookmarks.json"


def get(url):
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode())


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        text = resp.read().decode()
        return json.loads(text) if text else None


def runs(status=None):
    q = f"?pageSize=1&status={status}" if status else "?pageSize=1"
    return get(f"{WM}/workflowinstances{q}")["totalRecords"]


def find_series(args):
    """Series to send: per patient (one lookup each, in the order given), one study, or everything."""
    base = {"Modality": args.modality} if args.modality else {}
    if args.study:
        base["StudyInstanceUID"] = args.study
    queries = [{**base, "PatientID": p} for p in args.patient] if args.patient else [base]
    found = {s["ID"]: s for q in queries for s in post(f"{ORTHANC}/tools/find", {"Level": "Series", "Query": q, "Expand": True})}
    return [s for s in found.values() if s["MainDicomTags"].get("Modality") not in AI_OUTPUT_MODALITIES]


def bookmark_key(args):
    """One bookmark per PACS + AE + modality filter, so a run with another filter never skips this one's series."""
    return f"{ORTHANC} ae={args.ae} modality={args.modality or '*'}"


def check_export_destination():
    """Results go to the IG destination ORTHANC; it must be PACS_DICOM. `docker compose up` resets it to the
    practice Orthanc (upstream configure-ig) and only register.py applies .env, so refuse rather than misroute."""
    host, _, port = pacs.DICOM.rpartition(":")
    try:
        cur = get(f"{IG}/config/destination/ORTHANC")
    except urllib.error.HTTPError:
        cur = {}
    if cur.get("hostIp") != host or cur.get("port") != int(port):
        sys.exit(f"Results would go to {cur.get('hostIp')}:{cur.get('port')}, not PACS_DICOM={pacs.DICOM} "
                 f"(after 'docker compose up'?). Run: python3 LOCAL_SCRIPTS/register.py")


def read_bookmark(args):
    return json.loads(BOOKMARKS.read_text()).get(bookmark_key(args)) if BOOKMARKS.exists() else None


def save_bookmark(args, seq):
    marks = json.loads(BOOKMARKS.read_text()) if BOOKMARKS.exists() else {}
    marks[bookmark_key(args)] = seq
    tmp = BOOKMARKS.with_suffix(".tmp")
    tmp.write_text(json.dumps(marks, indent=1) + "\n")
    tmp.replace(BOOKMARKS)


def new_series(args, since):
    """Series that became stable after change `since`, filtered like find_series. Returns (series, last seq)."""
    # Deleting a resource also deletes its log entries, so the newest id can drop below the bookmark; new
    # entries still get higher ids (AUTOINCREMENT), so reading from the bookmark is always right.
    last = get(f"{ORTHANC}/changes?last")["Last"]
    ids, seq = {}, since
    while True:
        page = get(f"{ORTHANC}/changes?since={seq}&limit=1000")
        for c in page["Changes"]:
            if c["ChangeType"] == "StableSeries":
                ids[c["ID"]] = None          # keep arrival order, drop repeats
        seq = page["Last"]
        if page["Done"] or not page["Changes"]:
            break
    found = []
    for orthanc_id in ids:
        try:
            series = get(f"{ORTHANC}/series/{orthanc_id}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:             # deleted since; a re-import logs a new event
                continue
            raise
        modality = series["MainDicomTags"].get("Modality")
        if modality in AI_OUTPUT_MODALITIES or (args.modality and modality != args.modality):
            continue
        found.append(series)
    return found, max(since, seq, last)


def done_series(study_id, algorithm, cache={}):
    """Series UIDs in this study already referenced by an SR or SEG from `algorithm` ("name version")."""
    if study_id in cache:
        return cache[study_id]
    refs = set()
    for series in get(f"{ORTHANC}/studies/{study_id}/series"):
        tags = series["MainDicomTags"]
        if tags.get("Modality") not in AI_OUTPUT_MODALITIES or not tags.get("SeriesDescription", "").startswith(f"AI {algorithm}"):
            continue
        for instance in series["Instances"]:
            result = get(f"{ORTHANC}/instances/{instance}/tags?simplify")
            for study in result.get("CurrentRequestedProcedureEvidenceSequence", []):  # SR
                for ref in study.get("ReferencedSeriesSequence", []):
                    refs.add(ref.get("SeriesInstanceUID"))
            for ref in result.get("ReferencedSeriesSequence", []):  # SEG
                refs.add(ref.get("SeriesInstanceUID"))
    cache[study_id] = refs
    return refs


def wait_for_run(before_total, appear_timeout=90, finish_timeout=1800):
    """Wait for a new run to appear, then for nothing to be in progress. Returns a short outcome."""
    deadline = time.time() + appear_timeout
    while runs() <= before_total:
        if time.time() > deadline:
            return "no run started (IG ignored it, or no workflow for this AE)"
        time.sleep(2)
    deadline = time.time() + finish_timeout
    while runs("Created") > 0:
        if time.time() > deadline:
            return "TIMEOUT waiting for the run to finish"
        time.sleep(3)
    return "done"


def ae_workflow_ids(ae):
    """Workflow ids a series sent to `ae` starts: the AE's own list, else every workflow registered to that AE title."""
    ids = get(f"{IG}/config/ae/{ae}").get("workflows") or []
    if not ids:
        ids = [w["workflow_id"] for w in get(f"{WM}/workflows?pageSize=1000")["data"]
               if w["workflow"]["informatics_gateway"]["ae_title"] == ae]
    return set(ids)


def runs_in_progress(ids):
    """Runs of these workflows still in progress (status Created). Other models' runs don't count."""
    return sum(1 for w in get(f"{WM}/workflowinstances?status=Created&pageSize=10000")["data"] if w["workflow_id"] in ids)


def runs_started_since(ids, since_iso):
    """Runs of these workflows started at or after `since_iso`. The list is newest first, so read pages
    only until older runs appear, which keeps this cheap however long the run history is."""
    count, page = 0, 1
    while True:
        data = get(f"{WM}/workflowinstances?pageSize=200&pageNumber={page}")["data"]
        for w in data:
            if w["start_time"][:19] < since_iso:
                return count
            count += w["workflow_id"] in ids
        if len(data) < 200:
            return count
        page += 1


def send_parallel(args, to_send, appear_timeout=90, stall_timeout=1800):
    """Sliding window over this AE's workflows only: send while fewer than args.parallel of their runs are in
    progress. Senders for different models (different AEs/workflows) can run side by side. Returns the series sent."""
    ids = ae_workflow_ids(args.ae)
    k = max(1, len(ids))
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 5))   # WM times are UTC, same host clock
    pending = deque()               # (time sent, label) of sends whose runs haven't appeared yet
    last_total, carry = runs_started_since(ids, since), 0   # carry: appeared runs not yet matched to a send
    sent, last_change, last_state = [], time.time(), None

    def in_progress():
        nonlocal last_total, carry, last_change, last_state
        total, now = runs_started_since(ids, since), time.time()
        carry += total - last_total
        last_total = total
        while pending and carry >= k:          # oldest sends' runs have appeared
            pending.popleft()
            carry -= k
        while pending and now - pending[0][0] > appear_timeout:
            print(f"  no run appeared within {appear_timeout}s for {pending.popleft()[1]}")
        state = (runs_in_progress(ids), len(pending), total)
        if state != last_state:
            last_state, last_change = state, now
        return state[0] + len(pending) * k

    print(f"--parallel {args.parallel}: at most {args.parallel} runs in progress ({k} run(s) per series on {args.ae})")
    start = time.time()
    for i, (label, series) in enumerate(to_send, 1):
        while (busy := in_progress()) > 0 and busy + k > args.parallel:
            if time.time() - last_change > stall_timeout:
                print(f"STOPPED: nothing changed for {stall_timeout // 60} min (a run stuck?); sent {len(sent)} of {len(to_send)}")
                return sent
            time.sleep(3)
        post(f"{ORTHANC}/modalities/{args.ae}/store", {"Resources": [series["ID"]], "Synchronous": True})
        pending.append((time.time(), label))
        sent.append((label, series))
        print(f"{label}: sent ({i}/{len(to_send)}, {time.time() - start:.0f}s)")
    while in_progress() > 0:                   # let the last runs finish
        if time.time() - last_change > stall_timeout:
            print(f"STOPPED waiting: nothing changed for {stall_timeout // 60} min (a run stuck?)")
            break
        time.sleep(3)
    print(f"all sent series finished in {time.time() - start:.0f}s")
    return sent


def check_results(sent, algorithm):
    """Ask Orthanc which sent series now have an SR/SEG from `algorithm`; list the ones that don't."""
    missing, cache = [], {}
    for label, series in sent:
        if series["MainDicomTags"].get("SeriesInstanceUID") not in done_series(series["ParentStudy"], algorithm, cache):
            missing.append(label)
    print(f"result in Orthanc: {len(sent) - len(missing)} of {len(sent)} sent series ({algorithm})")
    for label in missing:
        print(f"  no result: {label}")
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--patient", nargs="+", metavar="MRN", help="PatientID(s)")
    target.add_argument("--study", help="StudyInstanceUID")
    target.add_argument("--all", action="store_true", help="every series in Orthanc")
    target.add_argument("--new", action="store_true", help="series stable since the last --new run (first run: set bookmark only)")
    ap.add_argument("--ae", default="LATERALITY", help="Orthanc modality to send to (default LATERALITY)")
    ap.add_argument("--modality", help="only send series with this Modality, e.g. OP")
    ap.add_argument("--skip-done", metavar="'ALGORITHM VERSION'", help="skip series that already have this SR/SEG")
    ap.add_argument("--dry-run", action="store_true", help="list what would be sent")
    ap.add_argument("--parallel", type=int, default=1, metavar="N",
                    help="keep up to N runs in progress (default 1: one series at a time); vessels ~7, laterality/disc up to ~28")
    args = ap.parse_args()

    if args.new:
        STATE_DIR.mkdir(exist_ok=True)
        lock = open(STATE_DIR / "send_new.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another send.py --new is running; nothing to do")
            return 0
        print(f"--new {time.strftime('%Y-%m-%d %H:%M:%S')} on {ORTHANC}")
        bookmark = read_bookmark(args)
        if bookmark is None:
            last = get(f"{ORTHANC}/changes?last")["Last"]
            if not args.dry_run:
                save_bookmark(args, last)
            print(f"first --new run: bookmark set to now (change {last}); nothing sent. Existing data: use --all.")
            return 0

    if not args.dry_run:
        check_export_destination()
    busy = runs_in_progress(ae_workflow_ids(args.ae)) > 0 if args.parallel > 1 else runs("Created") > 0
    if busy and args.new:   # unattended: not a failure; the bookmark stays, the next run picks these up
        print("runs still in progress (another sender?); nothing sent, bookmark unchanged")
        return 0
    if busy and args.parallel > 1:   # only this model's runs matter: other models' senders may run side by side
        sys.exit(f"A run of {args.ae}'s workflow is still in progress (another sender for the same model?); wait for it.")
    if busy:
        sys.exit("A run is still in progress; wait for it (or check LOCAL_SETUP 'What ran') before sending.")

    if args.new:
        series_list, new_bookmark = new_series(args, bookmark)
        print(f"changes {bookmark} -> {new_bookmark}")
    else:
        series_list = find_series(args)
    print(f"{len(series_list)} series matched")
    counts = {"sent": 0, "skipped": 0, "problems": 0}
    to_send = []
    for i, series in enumerate(series_list, 1):
        tags = series["MainDicomTags"]
        label = f"[{i}/{len(series_list)}] {tags.get('Modality', '?')} series {tags.get('SeriesInstanceUID', '?')}"
        if args.skip_done and tags.get("SeriesInstanceUID") in done_series(series["ParentStudy"], args.skip_done):
            print(f"{label}: already has an SR from {args.skip_done}, skipped")
            counts["skipped"] += 1
            continue
        if args.dry_run:
            print(f"{label}: would send to {args.ae}")
            continue
        to_send.append((label, series))

    if args.parallel > 1:
        sent = send_parallel(args, to_send) if to_send else []
        missing = check_results(sent, args.skip_done) if (args.skip_done and sent) else []
        if sent and not args.skip_done:
            print("(pass --skip-done '<algorithm> <version>' to have Orthanc checked for each series' result)")
        print(f"sent {len(sent)}, skipped {counts['skipped']}, without result {len(missing)}")
        if args.new and not args.dry_run and len(sent) == len(to_send):
            save_bookmark(args, new_bookmark)
        return 1 if missing or len(sent) < len(to_send) else 0

    for label, series in to_send:
        before, failed_before, start = runs(), runs("Failed"), time.time()
        post(f"{ORTHANC}/modalities/{args.ae}/store", {"Resources": [series["ID"]], "Synchronous": True})
        outcome = wait_for_run(before)
        if outcome == "done" and runs("Failed") > failed_before:
            outcome = "run FAILED (see LOCAL_SETUP 'What ran')"
        counts["sent"] += 1
        counts["problems"] += outcome != "done"
        print(f"{label}: {outcome} in {time.time() - start:.0f}s")

    print(f"sent {counts['sent']}, skipped {counts['skipped']}, problems {counts['problems']}")
    if args.new and not args.dry_run:
        save_bookmark(args, new_bookmark)
    return 1 if counts["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
