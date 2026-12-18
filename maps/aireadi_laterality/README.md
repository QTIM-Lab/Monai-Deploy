# AI-READI Laterality MAP (ResNet18)

A MONAI Application Package that classifies colour fundus photographs as left or right eye and writes
one DICOM SR per image that **references the image it scored** and lives in that image's study.

Research use only. The model is ours: a ResNet18 trained in [`AIREADI_Laterality_App/`](../../AIREADI_Laterality_App/),
not a MONAI model. This MAP runs what the App decided; its own concern is linked, idempotent results.

## Contract

| | |
|---|---|
| **Input** | Any DICOM tree at `/var/holoscan/input`: one image or a batch, nested directories, any mix of modalities. Non-DICOM files are ignored. |
| **Selected** | Series with `Modality == OP` and `ImageType` containing `COLOR` (`model_spec.SELECTION_RULES`); `Modality OP` also holds infrared, autofluorescence, OCT companion images and report screenshots. Within them, single-frame colour instances. Everything else is skipped, not an error. |
| **Output** | DICOM only, at `/var/holoscan/output`: one TID 1500 Comprehensive SR per scored image. Safe to C-STORE the whole folder. |
| **Each SR** | Same Patient and Study as its source; one AI series per study per model version; references the source SOP; UIDs derived from the source and version (re-runs reproduce the same files); `Laterality = Left/Right` (SCT 272741003 / 7771000 / 24028007) + `Probability` (DCM 122157); `SeriesDescription` `AI aireadi-laterality 0.2.0 - research use only`. |
| **Failure** | A bad instance is logged and skipped. The run fails only if instances were selected and none could be scored. |

## Build

From the repo root. Model files live in the warehouse, `/persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/<map>/model_versions/<version>/model/`.

```bash
# 1. New model only (App env): train, then copy model.ts to the warehouse and set MODEL_SHA256 in model_spec.py
cd AIREADI_Laterality_App && python train.py && cd -     # -> AIREADI_Laterality_App/models/model/model.ts
#    cp AIREADI_Laterality_App/models/model/model.ts /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/aireadi_laterality/model_versions/<version>/model/

# 2. Package (monai_deploy pyenv)
monai-deploy package maps/aireadi_laterality \
  -c maps/aireadi_laterality/app.yaml \
  -m /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/aireadi_laterality/model_versions/0.2.0 \
  -t aireadi_laterality:0.2.0 \
  --platform x86_64 -l INFO
# -> aireadi_laterality-x64-workstation-dgpu-linux-amd64:0.2.0
```

`-m` is one version folder; `MODEL_NAME` (`model`) is the folder inside it; `MODEL_SHA256` pins the file.
Keep the tag and the `-m` version in step with `ALGORITHM_VERSION`.

## Run on an AI-READI patient

```bash
P=1001; IN=/tmp/map_in_$P; OUT=/tmp/aireadi_laterality_out_$P
mkdir -p $IN $OUT && chmod 777 $OUT
for d in /persist/public_datasets/ai_readi/retinal_photography/cfp/*/$P; do cp -r $d $IN/$(basename $(dirname $d)); done
docker run --rm --gpus device=0 --ulimit stack=33554432 -v $IN:/var/holoscan/input:ro -v $OUT:/var/holoscan/output \
  aireadi_laterality-x64-workstation-dgpu-linux-amd64:0.2.0
PYTHONPATH=maps/aireadi_laterality python -m map_ops.verify_outputs $IN $OUT   # every SR linked to an input image
```

The launcher exits 0 even when the app crashes: read the log for `Application exited with 0`. Run the
container as its own user (no `--user`).

## Run in MONAI Deploy

```bash
cd MONAI_Deploy_Express
LOCAL_SCRIPTS/load_aireadi.sh 1001                                    # once, into the PACS
python3 LOCAL_SCRIPTS/send.py --patient 1001 --modality OP --ae LATERALITY --skip-done "aireadi-laterality 0.2.0"
python3 LOCAL_SCRIPTS/results.py 1001                                 # laterality SR count = colour photos
```

Workflow: `MONAI_Deploy_Express/workflows/aireadi-laterality.json` (router on colour OP → this MAP → export).

## Notes

**What the model does (model_spec.py).** Decode to RGB (pydicom 3, plus the training defect below),
resize to 224×224 (PIL bilinear), ImageNet-normalise, ResNet18, softmax; the class with the higher
probability is reported.

**Layout.**

```
maps/aireadi_laterality/
    model_spec.py        THE model-specific file: version, classes, codes, preprocessing, selection
    app.py               pipeline wiring; no model knowledge
    app.yaml             MAP manifest and resources
    requirements.txt     baked into the image; pydicom/highdicom pinned on purpose
    tools/
        check_preprocessing.py   model_spec vs the training cache, byte for byte
        make_test_batch.py       held-out patients + distractors, in Task Manager layout
        check_batch.py           links valid + accuracy vs ImageLaterality
    map_ops/             model-agnostic operators: SR writer, batched classifier, output checker
```

The pipeline is upstream's canonical one (`DICOMDataLoaderOperator` → `DICOMSeriesSelectorOperator` →
model → SR writer, as in the SDK's `breast_density_classifier_app`). Two pieces come from `map_ops/`,
both forced: the SDK's volume operator is monochrome-only, and its text SR writer does not reference the
source image. See `map_ops/README.md`.

**Model checks.**

```bash
python maps/aireadi_laterality/tools/check_preprocessing.py                     # matches training, ~10 s, no GPU
python maps/aireadi_laterality/tools/make_test_batch.py /tmp/lat_batch --patients 10   # test split + distractors
# run the MAP on /tmp/lat_batch as above, then:
python maps/aireadi_laterality/tools/check_batch.py /tmp/lat_batch /tmp/lat_out   # links + accuracy vs ImageLaterality
```

**New model: what to change**, all in `model_spec.py`, in one commit: bump `ALGORITHM_VERSION`; check
`CLASSES` is in output index order (nothing in `model.ts` records it); make `to_rgb`/`resize`/`preprocess`
reproduce training and prove it with `check_preprocessing.py`; narrow `SELECTION_RULES` if needed;
update `MODEL_SHA256`. `app.py` and `map_ops/` should not need to change.

**Known defect: double colour conversion.** pydicom 3 already returns RGB for YBR images;
`prepare_data.py` converts a second time (its comment describes pydicom 2), so the current model was
trained on miscoloured images. Inference reproduces it on purpose
(`REPRODUCE_TRAINING_DOUBLE_YBR_CONVERSION = True`). Fix at the next retrain: correct `prepare_data.py`,
set the flag `False`, bump `ALGORITHM_VERSION`, rerun `check_preprocessing.py`.

**SDK loader drops Optomed Aurora photos** (empty `SeriesNumber`); see `../fundus_vessels/README.md`.
