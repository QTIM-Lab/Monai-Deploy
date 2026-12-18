# Abnormal Optic Disc MAP (ConvNeXt V2)

A MONAI Application Package that classifies the optic disc in colour fundus photographs as **normal or
abnormal** and writes one DICOM SR per image that **references the image it scored** and lives in that
image's study.

Research use only. The model is Scott Kinder's (`kindersc`): ConvNeXt V2 base
(`facebook/convnextv2-base-22k-384`) with a binary head, task `abnormal_cfp_od`, seed 42,
`model_version 1.0.0`, checkpoint sha256 `450634df…5e4f`. Training, evaluation and his own package live in
`/scratch90/kindersc/aai/` (package: `monai_application_packages/cfp_od_app/app`). This MAP runs what he
decided; its own concern is linked, idempotent results.

## Contract

| | |
|---|---|
| **Input** | Any DICOM tree at `/var/holoscan/input`: one image or a batch, nested directories, any mix of modalities. Non-DICOM files are ignored. |
| **Selected** | Series with `Modality == OP` and `ImageType` containing `COLOR` (`model_spec.SELECTION_RULES`), any camera. Within them, single-frame 3-channel uint8 instances. Everything else is skipped, not an error. |
| **Output** | DICOM only, at `/var/holoscan/output`: one TID 1500 Comprehensive SR per image. Safe to C-STORE the whole folder. |
| **Each SR** | Same Patient and Study as its source; one AI series per study per model version; references the source SOP; UIDs derived from the source and version (re-runs reproduce the same files); *Optic disc appearance* (99QTIM `OD-APPEARANCE`, private: no verified standard code) = *Normal* (SCT 17621005) / *Abnormal* (SCT 263654008) + *Probability* (DCM 122157) of that class; `SeriesDescription` `AI abnormal-cfp-od 1.0.0 - research use only`. |
| **Failure** | A bad instance is logged and skipped. The run fails only if instances were selected and none could be scored. |

## Build

From the repo root. Model files live in the warehouse, `/persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/<map>/model_versions/<version>/model/`.

```bash
# 1. New checkpoint only: export best.pt -> model.ts where transformers is installed (here: his image),
#    straight into the warehouse; set MODEL_SHA256 in model_spec.py (see the tool's docstring)
SRC=/scratch90/kindersc/aai/monai_application_packages/cfp_od_app/app
W=/persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/abnormal_cfp_od/model_versions/<version>/model
docker run --rm --gpus device=0 --entrypoint python3 -e HF_HUB_OFFLINE=1 \
  -v $SRC:/src:ro -v $PWD/maps/abnormal_cfp_od/tools:/tools:ro -v $W:/out \
  abnormal-cfp-od-convnextv2-seed42-x64-workstation-dgpu-linux-amd64:1.1.0 \
  /tools/export_torchscript.py /src /src/models/convnext_seed42 /out/model.ts

# 2. Package (monai_deploy pyenv)
monai-deploy package maps/abnormal_cfp_od \
  -c maps/abnormal_cfp_od/app.yaml \
  -m /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/abnormal_cfp_od/model_versions/1.0.0 \
  -t abnormal_cfp_od:1.0.0 \
  --platform x86_64 -l INFO
# -> abnormal_cfp_od-x64-workstation-dgpu-linux-amd64:1.0.0
```

`-m` is one version folder; `MODEL_NAME` (`model`) is the folder inside it; `MODEL_SHA256` pins the file.
Keep the tag and the `-m` version in step with `ALGORITHM_VERSION`.

## Run on an AI-READI patient

```bash
P=1001; IN=/tmp/map_in_$P; OUT=/tmp/abnormal_cfp_od_out_$P
mkdir -p $IN $OUT && chmod 777 $OUT
for d in /persist/public_datasets/ai_readi/retinal_photography/cfp/*/$P; do cp -r $d $IN/$(basename $(dirname $d)); done
docker run --rm --gpus device=0 --ulimit stack=33554432 -v $IN:/var/holoscan/input:ro -v $OUT:/var/holoscan/output \
  abnormal_cfp_od-x64-workstation-dgpu-linux-amd64:1.0.0
PYTHONPATH=maps/abnormal_cfp_od python -m map_ops.verify_outputs $IN $OUT   # every SR linked to an input image
```

The launcher exits 0 even when the app crashes: read the log for `Application exited with 0`. Run the
container as its own user (no `--user`).

## Run in MONAI Deploy

```bash
cd MONAI_Deploy_Express
LOCAL_SCRIPTS/load_aireadi.sh 1001                                    # once, into the PACS
python3 LOCAL_SCRIPTS/send.py --patient 1001 --modality OP --ae ABNORMAL-OD --skip-done "abnormal-cfp-od 1.0.0"
python3 LOCAL_SCRIPTS/results.py 1001                                 # abnormal OD SR count = colour photos
```

Workflow: `MONAI_Deploy_Express/workflows/abnormal-cfp-od.json`. The `ABNORMAL-OD` AE must also exist in
the PACS's DicomModalities (practice Orthanc: `configs/orthanc.json`; the dashboard Orthanc: its own
config); until then send with `--ae MONAI-DEPLOY` (runs every model).

## Notes

**What the model does (model_spec.py).** Decode to RGB uint8 (pydicom 3 `pixel_array`, no extra colour
conversion: his `decode_image`); his `build_eval_transform`, copied verbatim: crop to the fundus contour
(threshold 20, margin 10), longest side to 384, zero-pad to 384×384, ImageNet-normalise; ConvNeXt V2 +
linear head → one logit. The exported `model.ts` outputs `[0, logit]`, so the shared classifier's softmax
gives exactly his `p_0, p_1` (sigmoid) and argmax his `y_pred` (abnormal when logit > 0).

| His (`cfp_od_app/app`) | Here |
|---|---|
| `transforms.py` (decode, crop, eval transform) | `model_spec.py`, verbatim |
| `model.py`, `checkpoint.load_bundle`, `best.pt`, `hf_backbone/` | `model.ts`, traced once by `tools/export_torchscript.py` (the MAP needs no `transformers`) |
| `predictions.py` (sigmoid, `logit > 0`) | `[0, logit]` output + shared softmax/argmax |
| `model_config.json` | `model_spec.py` constants |
| operators, `inputs.py` (request.json, CSVs), `output.py` (CSV/JSON) | `app.py` + `map_ops/` (DICOM SR out, linked, deterministic) |

**Layout.**

```
maps/abnormal_cfp_od/
    model_spec.py        THE model-specific file: version, codes, preprocessing, selection
    app.py               pipeline wiring; no model knowledge (aireadi_laterality's)
    app.yaml             MAP manifest and resources
    requirements.txt     baked into the image; torch/numpy/albumentations/opencv pinned to his parity env
    tools/
        export_torchscript.py  his checkpoint -> model.ts; checks traced == eager
        check_parity.py        MAP SRs vs his predictions_*.csv on the same DICOMs
    map_ops/             aireadi_laterality's, plus the optional MODEL_SHA256 check
```

**Parity with his package** (his 483 DICOMs; patient data, so output in /tmp, deleted after): class agrees
483/483; probabilities differ by up to 3e-4 (TF32 off and his JPEG decoder ruled out; cause open). His
DICOMs are readable only inside a container, so the check runs in the image:

```bash
IN=/scratch90/kindersc/aai/monai_application_packages/cfp_od_app/app/input/input_dicoms_seed42
REF=/scratch90/kindersc/aai/monai_application_packages/output_dicoms_map
IMG=abnormal_cfp_od-x64-workstation-dgpu-linux-amd64:1.0.0
OUT=$(mktemp -d) && chmod 777 $OUT
docker run --rm --gpus device=0 -v $IN/images:/var/holoscan/input:ro -v $OUT:/var/holoscan/output $IMG
docker run --rm --entrypoint python3 -v $IN:/in:ro -v $REF:/ref:ro -v $OUT:/out:ro $IMG \
  /opt/holoscan/app/tools/check_parity.py /in/images /out /in/test.csv /ref/predictions_test.csv /in/val.csv /ref/predictions_val.csv
rm -rf $OUT
```

**His own form.** `Abnormal_CFP_OD_App_maps/` (+ `CHANGES.txt`) shows his package made Express-compatible
in ~65 changed lines; `Abnormal_CFP_OD_App/KEEP_YOUR_FORM.txt` explains the split.

**SDK loader drops Optomed Aurora photos** (empty `SeriesNumber`); see `../fundus_vessels/README.md`.
