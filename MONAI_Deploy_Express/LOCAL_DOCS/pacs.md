# PACS: pointing Express at an Orthanc

Express treats one Orthanc as "the PACS". The coupling is DICOM only, in two directions:

| Direction | Needs |
|---|---|
| PACS → Express | the PACS has DicomModalities `MONAI-DEPLOY`, `LATERALITY`, `VESSELS`, `DISC-FOVEA` → `informatics-gateway:104` |
| Express → PACS | the IG export destination `ORTHANC` (all workflows use it) → `PACS_DICOM`, set by `register.py` |

The IG accepts images from any sender (`rejectUnknownSources: false`), so nothing else is switched.
The scripts (`send.py`, `results.py`) also use the PACS REST API at `PACS_URL`.

## Switch

Edit the PACS block in `.env` (swap the commented dashboard lines in, or out), then:

```bash
docker compose up -d                      # recreates mdl-ig with/without the dashboard network
python3 LOCAL_SCRIPTS/register.py         # re-points destination ORTHANC, prints C-ECHO ok/FAILED
read -rsp "PACS login (user:pass): " PACS_LOGIN && export PACS_LOGIN   # once per terminal (else prompted)
```

Dashboard mode: `COMPOSE_FILE` adds `docker-compose.dashboard.yml`, which joins `mdl-ig` to
`cu_aai_dashboard_default`. Start the dashboard first (that network is external). Its Orthanc is reached as
`dashboard-orthanc`, a network alias set in the dashboard's compose: its service name `orthanc` would be
ambiguous once the IG is on both networks, and the IG rejects container names with underscores.

## Who deletes what

Express only adds to a PACS (results are new series; Orthanc `OverwriteInstances` false). Deleting:

| Command | Practice Orthanc | Any other PACS |
|---|---|---|
| `reset.sh orthanc` / `all` | all patients / its storage | never touched |
| `results.py <MRN>... --clear` | AI series (`SeriesDescription` "AI …") | same: only Express's own results |
| `results.py <MRN>... --delete` | whole patients | refused |
| `upload.sh` | loads images | never touched (the dashboard loads its own) |

Full wipes of the dashboard are the dashboard's job. Re-running a demo: `--clear` that patient's results
(keep-first: a re-send adds nothing while the result exists), then send again.
