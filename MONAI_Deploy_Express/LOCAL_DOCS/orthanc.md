# Orthanc (practice instance)

Container `mdl-orthanc`, config `configs/orthanc.json`, data `.md/orthanc/`. Stands in for the real
Orthanc on another server. It knows nothing about MONAI: `MONAI-DEPLOY` is just a DICOM modality.

```json
"DicomModalities": {
  "MONAI-DEPLOY": ["MONAI-DEPLOY", "informatics-gateway", 104],   // auto-run target
  "LATERALITY":   ["LATERALITY",   "informatics-gateway", 104],   // per-MAP AEs: tests, backfills
  "VESSELS":      ["VESSELS",      "informatics-gateway", 104]
}
```

## The auto-route Lua (`configs/orthanc-autoroute.lua`)

Mounted by `docker-compose.override.yml`, loaded by `"LuaScripts"` in `orthanc.json`.

- Fires on `OnStableSeries`: `StableAge` seconds (15) after a series stops receiving instances.
- Sends that series to `MONAI-DEPLOY`, unless its first instance's `RemoteAET` is `MONAISCU`.
- Per series, not per study: results land in the source study, so a study trigger would re-fire on
  every result.
- No modality or SOP class logic on purpose. Which AI runs is the workflow router's job; what MONAI
  accepts is the IG AE's.

`MONAISCU` is the IG's **export** AE (`dicom.scu.aeTitle` in `configs/informatics-gateway.json`). It is
not `MONAI-DEPLOY`, the AE the IG listens on. If the two drift, the IG's `ignoredSopClasses` still stops
a loop.

**Off by default:** `ORTHANC_AUTOROUTE=off` in `.env` (the override passes it in as `AUTOROUTE`), because overlapping
runs delay exports (IG bug, PR #544). Turn on: `ORTHANC_AUTOROUTE=on docker compose up -d orthanc`; a plain
`docker compose up -d orthanc` turns it off again. Images in `.md/orthanc/` survive either.

**`OverwriteInstances: false`** (upstream: true): a result already stored is never replaced. A re-send of the same
SOP Instance UID is answered with success and ignored (`Instance already stored` in the log), so exports still
succeed. Our MAPs (laterality 0.2.0+, VascX 0.2.0+) use deterministic UIDs, so re-sends never duplicate or overwrite;
a new model version has new UIDs and is stored alongside.

Changes take effect on `docker compose restart orthanc`. Check it: `docker logs mdl-orthanc 2>&1 | grep autoroute`.

## Moving to the real Orthanc

Another Orthanc on this host (e.g. the CU AAI dashboard's) is a switch in `.env`: [pacs.md](pacs.md).
Express keeps this one as its practice PACS. On another server, additionally: expose IG port 104 beyond
`127.0.0.1` (firewalled to that host), set `PACS_DICOM` to that server, and give it the modalities plus,
if wanted, a sender rule (Lua, Python plugin, whatever its admin prefers) that skips `MONAISCU`.
