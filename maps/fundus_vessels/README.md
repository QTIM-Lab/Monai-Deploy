# Fundus Vessels MAP (VascX)

A MONAI Application Package that segments the retinal blood vessels in colour fundus photographs and
writes one DICOM SEG per image that **references the image it segmented** and lives in that image's study.

Research use only. The model is third-party: VascX (Erasmus MC), AGPL-3.0. Choosing and checking it
happens in [`VascX_App/`](../../VascX_App/) (including the comparison with the paper's model). This MAP
runs what the App decided; its own concern is linked, idempotent results.

## Contract

| | |
|---|---|
| **Input** | Any DICOM tree at `/var/holoscan/input`: one image or a batch, nested directories, any mix of modalities. Non-DICOM files are ignored. |
| **Selected** | Series with `Modality == OP` and `ImageType` containing `COLOR` (`model_spec.SELECTION_RULES`), any camera. Within them, single-frame colour instances no wider than 1.6:1 (mosaics skipped: the fundus crop would cover only one field). Everything else is skipped, not an error. |
| **Output** | DICOM only, at `/var/holoscan/output`: one binary Segmentation (SEG) per image, on the source's own pixel grid. Safe to C-STORE the whole folder. |
| **Each SEG** | Same Patient and Study as its source; one AI series per study per model version; references the source SOP; UIDs derived from the source and version (re-runs reproduce the same files; `map_ops/seg_builder.py`); one segment "Retinal blood vessels" (SCT 59820001, region Retina SCT 5665001); `SeriesDescription` `AI vascx-vessels 0.2.0 - research use only`. |
| **Failure** | A bad instance is logged and skipped. The run fails only if instances were selected and none could be segmented. |

## Build

From the repo root. Model files live in the warehouse, `/persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/<map>/model_versions/<version>/model/`.

```bash
# 1. New model only: fetch the published weights (sha256-checked), copy to the warehouse, set MODEL_SHA256
bash VascX_App/fetch_model.sh                     # -> VascX_App/models/vessels/vessels_may26.ts (TorchScript)
#    cp VascX_App/models/vessels/vessels_may26.ts /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/fundus_vessels/model_versions/<version>/model/

# 2. Package (monai_deploy pyenv)
monai-deploy package maps/fundus_vessels \
  -c maps/fundus_vessels/app.yaml \
  -m /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/fundus_vessels/model_versions/0.2.0 \
  -t fundus_vessels:0.2.0 \
  --platform x86_64 -l INFO
# -> fundus_vessels-x64-workstation-dgpu-linux-amd64:0.2.0
```

`-m` is one version folder; `MODEL_NAME` (`model`) is the folder inside it; `MODEL_SHA256` pins the file.
Keep the tag and the `-m` version in step with `ALGORITHM_VERSION`.

## Run on an AI-READI patient

```bash
P=1001; IN=/tmp/map_in_$P; OUT=/tmp/fundus_vessels_out_$P
mkdir -p $IN $OUT && chmod 777 $OUT
for d in /persist/public_datasets/ai_readi/retinal_photography/cfp/*/$P; do cp -r $d $IN/$(basename $(dirname $d)); done
docker run --rm --gpus device=0 --ulimit stack=33554432 -v $IN:/var/holoscan/input:ro -v $OUT:/var/holoscan/output \
  fundus_vessels-x64-workstation-dgpu-linux-amd64:0.2.0
PYTHONPATH=maps/fundus_vessels python -m map_ops.verify_outputs $IN $OUT   # every SEG linked to an input image
```

The launcher exits 0 even when the app crashes: read the log for `Application exited with 0`. Run the
container as its own user (no `--user`).

## Run in MONAI Deploy

```bash
cd MONAI_Deploy_Express
LOCAL_SCRIPTS/load_aireadi.sh 1001                                    # once, into the PACS
python3 LOCAL_SCRIPTS/send.py --patient 1001 --modality OP --ae VESSELS --skip-done "vascx-vessels 0.2.0"
python3 LOCAL_SCRIPTS/results.py 1001                                 # vessels SEG count = colour photos (no mosaics)
# after changing model_spec.py or map_ops/seg_builder.py: re-runs must reproduce the same SEGs
docker run --rm --gpus device=0 --network host --entrypoint python3 \
  fundus_vessels-x64-workstation-dgpu-linux-amd64:0.2.0 /opt/holoscan/app/tools/check_idempotency.py --patient 1001
```

Workflow: `MONAI_Deploy_Express/workflows/fundus-vessels.json`. Sending again without `--skip-done` must
not change the SEG count (same UIDs; Orthanc keeps what it has).

## Notes

**What the model does (model_spec.py).** Decode to RGB (pydicom 3, no extra colour conversion); find the
fundus circle and warp it to 1024×1024 (upstream's `retinalysis-fundusprep`); ImageNet-normalise; run the
model on the image and its 3 flips, average logits, softmax; warp the vessel probability back to the
original image; threshold at 0.5. Copied from the App's `VascX_App/vessels.py`, where
`compare_paper_model.py` shows it matches the authors' code and the paper's model.

**Layout.**

```
maps/fundus_vessels/
    model_spec.py        THE model-specific file: version, segment codes, inference, selection
    app.py               pipeline wiring; no model knowledge
    app.yaml             MAP manifest and resources
    requirements.txt     baked into the image; pydicom/highdicom/fundusprep pinned on purpose
    tools/
        check_idempotency.py   re-runs reproduce the same SEGs; runs inside the image, on data in Orthanc
    map_ops/             model-agnostic: per-image segmenter, SEG writer, output checker
```

Same pipeline shape as `aireadi_laterality`, with a segmenter and SEG writer in place of the classifier
and SR writer. **Why our own SEG writer:** in SDK 4.0.0 `DICOMSegmentationWriterOperator` writes one SEG
per run, and highdicom 0.28 fails on Ophthalmic Photography sources (`map_ops/seg_builder.py`).

**New model (e.g. our SegFormer)**, all in `model_spec.py`: bump `ALGORITHM_VERSION`, rewrite `segment()`
(returns a `(Rows, Columns)` uint8 mask on the source grid), put the file in the warehouse, update
`MODEL_SHA256`, after checking it in its own App folder. `app.py` and `map_ops/` should not need to change.

**SDK loader drops Optomed Aurora photos.** Their `SeriesNumber` is empty; `DICOMDataLoaderOperator`
(4.0.0) calls `int(None)` and discards the instance with only a warning. Affects every MAP using the SDK
loader. Not fixed here.

**OHIF doesn't overlay the SEG on the photo** (2026-11-19). It lists it as "unsupported display set" on
colour fundus photos (it rejects the device's own retinal-layer SEG too). The SEG is standard and linked;
the dashboard draws the mask itself. Disc/fovea SR boxes *do* overlay in OHIF plugin 1.8.
