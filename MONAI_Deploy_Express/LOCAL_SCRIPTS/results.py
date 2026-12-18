#!/usr/bin/env python3
"""Per patient: colour photos and how many have each model's result in the PACS Orthanc (PACS_URL in .env).

    python3 LOCAL_SCRIPTS/results.py 1019 7115 7034            # table
    python3 LOCAL_SCRIPTS/results.py 1019 7115 7034 --clear    # delete their AI results first (photos stay)
    python3 LOCAL_SCRIPTS/results.py 7115 --delete             # delete the whole patient (practice Orthanc only)
    python3 LOCAL_SCRIPTS/results.py --all                     # table for every patient in the PACS (slow when it's big)
    python3 LOCAL_SCRIPTS/results.py --all --clear             # delete every AI result series in the PACS, nothing else

"expected" = colour photos a MAP can process: not Optomed Aurora (the SDK loader drops them: empty
SeriesNumber) and not a mosaic (wider than 1.6:1). A complete run gives expected == each model's count.
--clear deletes only series whose SeriesDescription starts with "AI " (our MAP outputs), so the next run's
results can be watched arriving; Orthanc never overwrites, so without it a re-run changes nothing visible.
"""
import argparse
import json
import urllib.request

import pacs

ORTHANC = pacs.connect()
MODELS = {"laterality SR": "AI aireadi-laterality", "vessels SEG": "AI vascx-vessels", "disc/fovea SR": "AI disc-fovea-detection",
          "abnormal OD SR": "AI abnormal-cfp-od",
          "abnormal OCTA SR": "AI abnormal-octa-inner"}


def call(path, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(ORTHANC + path, data, method=method)) as r:
        return json.loads(r.read() or b"null")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("patients", nargs="*", metavar="MRN")
    ap.add_argument("--all", action="store_true", help="every patient in the PACS")
    ap.add_argument("--clear", action="store_true", help="delete these patients' AI result series first")
    ap.add_argument("--delete", action="store_true", help="delete these patients entirely (photos and results)")
    args = ap.parse_args()
    if args.delete and not pacs.IS_PRACTICE:
        ap.error(f"--delete only works on the practice Orthanc; {ORTHANC} owns its patients (--clear is fine)")
    if args.all == bool(args.patients):
        ap.error("give MRNs or --all (not both)")
    if args.all and args.delete:
        ap.error("--all --delete would empty the Orthanc; use LOCAL_SCRIPTS/reset.sh orthanc (practice only)")
    if args.all and args.clear:  # one query for all AI series; no per-patient table (could be thousands)
        ai = call("/tools/find", {"Level": "Series", "Query": {"SeriesDescription": "AI *"}})
        for orthanc_id in ai:
            call(f"/series/{orthanc_id}", method="DELETE")
        print(f"deleted {len(ai)} AI result series from {ORTHANC}")
        return
    if args.all:
        args.patients = sorted({p["MainDicomTags"].get("PatientID", "") for p in call("/patients?expand")})

    print(f"{'patient':>9} {'colour':>7} {'expected':>9} " + " ".join(f"{m:>14}" for m in MODELS))
    for pid in args.patients:
        if args.delete:
            for orthanc_id in call("/tools/find", {"Level": "Patient", "Query": {"PatientID": pid}}):
                call(f"/patients/{orthanc_id}", method="DELETE")
        series = call("/tools/find", {"Level": "Series", "Query": {"PatientID": pid}, "Expand": True})
        if args.clear:
            for s in series:
                if s["MainDicomTags"].get("SeriesDescription", "").startswith("AI "):
                    call(f"/series/{s['ID']}", method="DELETE")
            series = call("/tools/find", {"Level": "Series", "Query": {"PatientID": pid}, "Expand": True})
        colour = expected = 0
        counts = dict.fromkeys(MODELS, 0)
        for s in series:
            desc = s["MainDicomTags"].get("SeriesDescription", "")
            for model, prefix in MODELS.items():
                if desc.startswith(prefix):
                    counts[model] += len(s["Instances"])
            if s["MainDicomTags"].get("Modality") == "OP":
                for i in s["Instances"]:
                    t = call(f"/instances/{i}/simplified-tags")
                    if "COLOR" in t.get("ImageType", "").upper():
                        colour += 1
                        aurora = not t.get("SeriesNumber")
                        mosaic = int(t.get("Columns", 1)) / int(t.get("Rows", 1)) > 1.6
                        expected += not (aurora or mosaic)
        print(f"{pid:>9} {colour:>7} {expected:>9} " + " ".join(f"{counts[m]:>14}" for m in MODELS))


if __name__ == "__main__":
    main()
