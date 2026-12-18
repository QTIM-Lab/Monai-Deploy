# Local setup — control sheet

Upstream MONAI Deploy Express 0.6.0 on this host. `README.md` and `docker-compose.yml` are upstream and
unmodified; our changes are listed at the bottom. Detail per service: [LOCAL_DOCS/](LOCAL_DOCS/).

## Run

```bash
cd MONAI_Deploy_Express                                   # .env uses ${PWD}
mkdir -p .md/{minio,rabbitmq,orthanc,mongodb,mdtm,mdig}  # first time only
docker compose up -d   |   docker compose ps   |   docker compose down
```

| Service | URL (localhost only; forward the port) | Login |
|---|---|---|
| Orthanc (practice PACS) | http://127.0.0.1:18042 (DICOM 14242) | none |
| Informatics Gateway API | http://127.0.0.1:5000 (DICOM 104) | none |
| Workflow Manager API | http://127.0.0.1:5001 | none |
| RabbitMQ / MinIO | http://127.0.0.1:15672 / :9001 | admin/admin, minioadmin/minioadmin |

## PACS: which Orthanc Express works against

One PACS at a time, set in `.env` (`PACS_DICOM`, `PACS_URL`; dashboard lines are there, commented). Practice
`mdl-orthanc` is the default; the dashboard's Orthanc is the other. Switch, then
`docker compose up -d && python3 LOCAL_SCRIPTS/register.py`. Login for a real PACS: `export PACS_LOGIN=user:pass`
or the scripts prompt (never in a file). Express only deletes from the practice Orthanc. [pacs.md](LOCAL_DOCS/pacs.md)

## How a scan flows

```
send.py ─▶ IG AE MONAI-DEPLOY ─▶ every workflow ─▶ router ─▶ MAP ─▶ export ─▶ PACS (same study)
send.py ─▶ IG AE LATERALITY / VESSELS / DISC-FOVEA / ABNORMAL-OD / OCTA-INNER ─▶ only that model's workflow
```

| Filter | Where | Rule |
|---|---|---|
| 1. Send | `send.py`, or the auto-run Lua (**off by default**) | chosen series; Lua skips anything from `MONAISCU` |
| 2. Accept | IG AEs (`configs/config-ig.sh`) | per **series**; SR and SEG dropped (loop guard) |
| 3. Choose | workflow `router` | `Modality == 'OP' AND ImageType CONTAINS ['COLOR','Color']` |
| 4. See | MAP `model_spec.SELECTION_RULES` | same rule, owned by the model |

Results are deterministic per (image, model version) and Orthanc never overwrites, so re-sends add nothing.
Auto-run: `ORTHANC_AUTOROUTE=on docker compose up -d orthanc` (why it's off: [orthanc.md](LOCAL_DOCS/orthanc.md)).

## Scripts (`LOCAL_SCRIPTS/`, safe to re-run; system python is fine)

```bash
LOCAL_SCRIPTS/reset.sh orthanc|monai|all     # clear practice images | MONAI state | everything; re-registers
python3 LOCAL_SCRIPTS/register.py            # after editing workflows/*.json or adding a MAP AE
LOCAL_SCRIPTS/upload.sh <dicom folder>       # load DICOM into practice Orthanc (refuses while auto-run is on)
LOCAL_SCRIPTS/load_aireadi.sh <id>... [--replace]   # load AI-READI participants (AIREADI_ROOT in .env)
python3 LOCAL_SCRIPTS/results.py <MRN>... | --all   # per patient: colour photos vs each model's results [--clear | --delete]
python3 LOCAL_SCRIPTS/runs.py                # recent runs classified: succeeded / export stuck / router only / MAP failed
python3 LOCAL_SCRIPTS/send.py --patient <MRN>... | --study <UID> | --all | --new  --modality OP \
        [--ae LATERALITY|VESSELS|DISC-FOVEA|ABNORMAL-OD|OCTA-INNER|MONAI-DEPLOY] [--skip-done "aireadi-laterality 0.2.0"] [--parallel N]
```

Copy-paste examples (the line above is a template: `a|b` means pick one, it is not a shell pipe):
```bash
python3 LOCAL_SCRIPTS/send.py --patient 7034 --modality OP --ae VESSELS    --parallel 7  --skip-done "vascx-vessels 0.2.0"
python3 LOCAL_SCRIPTS/send.py --patient 7034 --modality OP --ae LATERALITY --parallel 28 --skip-done "aireadi-laterality 0.2.0"
python3 LOCAL_SCRIPTS/send.py --patient 7034 --modality OP --ae DISC-FOVEA --parallel 28 --skip-done "disc-fovea-detection 0.1.0"
```

`--new` = only series that became stable since the last `--new` run (Orthanc's change log; bookmark per PACS + AE +
modality in `.md/send_bookmarks.json`; first run of each just sets it to now). For a hook after each import or cron; a second copy
exits quietly. Hook: `send.py --new --modality OP --ae MONAI-DEPLOY --parallel 7 --skip-done "vascx-vessels 0.2.0" >> .md/send_new.log 2>&1 &`

`send.py`: default one series at a time, waits for each run (~15–20 s per colour series, ~6 s per skipped one).
Default AE `LATERALITY`; `MONAI-DEPLOY` = all models. `--parallel N` (fixed IG/WM only) keeps up to N runs in
progress, sending the next series as each finishes; N is bounded by GPU memory: each model has its own GPU (`GPU_<WORKFLOW>` in `.env`, applied by `register.py`;
here laterality 0, vessels 1, disc/fovea 2; unset = 0), so vessels ~7, laterality/disc up to ~28. With `--skip-done` it then checks Orthanc for each sent series' result and
lists those without; re-run the same command to resend only those. Use it for getting results; the all-at-once loop in
[LOCAL_PATCHES/TESTING.md](LOCAL_PATCHES/TESTING.md) is a stress test (vessels at that width runs out of GPU memory).

## Everyday commands

```bash
curl -s "http://127.0.0.1:5001/workflowinstances?pageSize=100000" | python3 -c "
import sys,json; d=json.load(sys.stdin)['data']
for w in sorted(d, key=lambda w: w['start_time'])[-10:]: print(w['start_time'][:19], w['status'], [(t['task_id'], t['status']) for t in w['tasks']])"
docker logs mdl-ig --since 10m                                       # receive, ignore, export
docker container prune -f --filter label=org.monai.deploy.app-sdk    # exited MAP containers
```

## Gotchas

- **Overlapping runs lose results with the stock images**: IG refuses a second export ("already queued", ~30 min
  delay; PR #544) and WM's router misfires under concurrency (run "Succeeded", MAP never ran). **Fixed locally**
  by patched images: `LOCAL_PATCHES/switch.sh fixed` (51/51 concurrent runs OK; currently `stock` for testing).
  [LOCAL_PATCHES/](LOCAL_PATCHES/README.md), hands-on comparison [TESTING.md](LOCAL_PATCHES/TESTING.md)
- **Task Manager** runs jobs in parallel and leaves exited containers. [task-manager.md](LOCAL_DOCS/task-manager.md)
- **IG rejects all DICOM above the disk watermark** (`/scratch90` ~97% full; set to 99).
- **MinIO is scratch**, kept per workflow `dataRetentionDays` (1 day). [storage.md](LOCAL_DOCS/storage.md)
- MAP images aren't in git (build per `../maps/`); workflows/AEs live in MongoDB (`register.py` restores them).

## Upstream

`git subtree` of `Project-MONAI/monai-deploy` at `0c1f13a`; taking updates: [upstream.md](LOCAL_DOCS/upstream.md).

## Local changes

| File | Change | Why |
|---|---|---|
| `.env` | ports on `127.0.0.1`; Orthanc 14242/18042; MinIO image; `ORTHANC_AUTOROUTE=off`; `AIREADI_ROOT`; `GPU_<WORKFLOW>` per model | security; dashboard owns 4242/8042; image gone; export bug; test data path; spread models over GPUs |
| `.env` images, `LOCAL_PATCHES/` | `switch.sh stock\|pr\|fixed`: stock ghcr images, or builds of the fix branches in `../upstream/` (IG PR #544, WM `fix-parser-race`) | overlapping runs lost results |
| `.env` PACS block, `docker-compose.dashboard.yml`, `LOCAL_SCRIPTS/pacs.py` | **new**: choose the PACS; IG joins the dashboard network; scripts follow `PACS_URL` | demo against the dashboard's Orthanc |
| `docker-compose.override.yml` | MinIO as root; Lua mount; `AUTOROUTE` switch; OHIF viewer on | Bitnami image; auto-run; see SR boxes on the image |
| `configs/orthanc.json` | Lua, `StableAge` 15, modalities `LATERALITY`/`VESSELS`/`DISC-FOVEA`/`ABNORMAL-OD`/`OCTA-INNER`, `OverwriteInstances` false | auto-run; targeted runs; never replace results |
| `configs/orthanc-autoroute.lua` | **new** | stand-in for a PACS routing rule |
| `configs/informatics-gateway.json` | `watermarkPercent` 99 | full disk |
| `configs/config-ig.sh` | grouping per series, `ignoredSopClasses` | correct routing; loop guard |
| `workflows/*.json` | **new**: laterality (SR), fundus-vessels (SEG), disc-detection (SR with boxes), abnormal-cfp-od (SR), abnormal-octa-inner (SR per OCTA pair) | the pipelines |
| `LOCAL_SETUP.md`, `LOCAL_DOCS/`, `LOCAL_SCRIPTS/` | **new** | this |
