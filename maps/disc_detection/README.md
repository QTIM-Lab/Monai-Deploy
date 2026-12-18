# Disc + Fovea Detection MAP (RetinaNet)

A MONAI Application Package that finds the optic disc and the fovea in colour fundus photographs and
writes one DICOM SR per image. Each box is a **rectangle drawn on the source image** (coordinates in its
own pixels), so a viewer can overlay it and a program can read it without touching pixels.

Research use only. The model, its labels and its evaluation live in [`Disc_Detection_App/`](../../Disc_Detection_App/):
torchvision RetinaNet trained on AI-READI with **VascX-made labels, not clinician labels**. This MAP runs
what the App decided; its own concern is linked, idempotent results.

## Contract

| | |
|---|---|
| **Input** | Any DICOM tree at `/var/holoscan/input`: one image or a batch, nested directories, any mix of modalities. Non-DICOM files are ignored. |
| **Selected** | Series with `Modality == OP` and `ImageType` containing `COLOR` (`model_spec.SELECTION_RULES`), any camera. Within them, single-frame colour instances no wider than 1.6:1 (mosaics skipped). Everything else is skipped, not an error. |
| **Output** | DICOM only, at `/var/holoscan/output`: one TID 1500 Comprehensive SR per image. Safe to C-STORE the whole folder. |
| **Each SR** | Same Patient and Study as its source; one AI series per study per model version; references the source SOP; UIDs derived from the source and version (re-runs reproduce the same files); `SeriesDescription` `AI disc-fovea-detection 0.1.0 - research use only`. |
| **Per structure** | Found: a TID 1410 Planar ROI group, Finding = *Optic disc structure* (SCT 81016008) or *Structure of fovea centralis* (SCT 67046006), Image Region = closed `POLYLINE` rectangle (x0,y0 → x1,y1, DICOM pixel convention) on the source image, *Certainty of Finding* (DCM 111012) = the detector's score, 0–1, not a calibrated probability. Not found: that Finding with *Presence of property = Absent* (e.g. the disc in a temporal peripheral field). |
| **Failure** | A bad instance is logged and skipped. The run fails only if instances were selected and none could be processed. |

## Build

From the repo root. Model files live in the warehouse, `/persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/<map>/model_versions/<version>/model/`.

```bash
# 1. New model only (vascx env, no activate needed): export best.pt -> TorchScript .ts, copy to the warehouse,
#    set MODEL_SHA256 in model_spec.py to the SHA-256 it prints (re-exporting changes the bytes)
$(pyenv root)/versions/vascx/bin/python Disc_Detection_App/export_model.py   # -> Disc_Detection_App/export/retinanet/<run>.ts
#    cp Disc_Detection_App/export/retinanet/<run>.ts /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/disc_detection/model_versions/<version>/model/

# 2. Package (monai_deploy pyenv)
monai-deploy package maps/disc_detection \
  -c maps/disc_detection/app.yaml \
  -m /persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/disc_detection/model_versions/0.1.0 \
  -t disc_detection:0.1.0 \
  --platform x86_64 -l INFO
# -> disc_detection-x64-workstation-dgpu-linux-amd64:0.1.0
```

`-m` is one version folder; `MODEL_NAME` (`model`) is the folder inside it; `MODEL_SHA256` pins the file.
Keep the tag and the `-m` version in step with `ALGORITHM_VERSION`.

## Run on an AI-READI patient

```bash
P=1001; IN=/tmp/map_in_$P; OUT=/tmp/disc_detection_out_$P
mkdir -p $IN $OUT && chmod 777 $OUT
for d in /persist/public_datasets/ai_readi/retinal_photography/cfp/*/$P; do cp -r $d $IN/$(basename $(dirname $d)); done
docker run --rm --gpus device=0 --ulimit stack=33554432 -v $IN:/var/holoscan/input:ro -v $OUT:/var/holoscan/output \
  disc_detection-x64-workstation-dgpu-linux-amd64:0.1.0
PYTHONPATH=maps/disc_detection python -m map_ops.verify_outputs $IN $OUT   # every SR linked to an input image
```

The launcher exits 0 even when the app crashes: read the log for `Application exited with 0`. Run the
container as its own user (no `--user`).

## Run in MONAI Deploy

```bash
cd MONAI_Deploy_Express
LOCAL_SCRIPTS/load_aireadi.sh 1001                                    # once, into the PACS
python3 LOCAL_SCRIPTS/send.py --patient 1001 --modality OP --ae DISC-FOVEA --skip-done "disc-fovea-detection 0.1.0"
python3 LOCAL_SCRIPTS/results.py 1001                                 # disc/fovea SR count = colour photos (no mosaics)
# after changing model_spec.py or map_ops/sr_builder.py: re-runs must reproduce the same SRs
docker run --rm --gpus device=0 --network host --entrypoint python3 \
  disc_detection-x64-workstation-dgpu-linux-amd64:0.1.0 /opt/holoscan/app/tools/check_idempotency.py --patient 1001
```

Workflow: `MONAI_Deploy_Express/workflows/disc-detection.json`. To look at the boxes, the App's hand-check
sheet draws the SR's (magenta) over its own: `python Disc_Detection_App/handcheck.py --patient 1001` (vascx env).

## Notes

**What the model does (model_spec.py).** Decode to RGB (pydicom 3, no extra colour conversion), as
training's `prepare_cache.py`; find the fundus circle and warp it to 512×512 (`retinalysis-fundusprep`, as
in training); RetinaNet on the [0, 1] crop (it normalises inside), top-scoring box per class; map the box
back through the crop's inverse transform (scale + shift, so it stays a rectangle); round to 0.1 px and the
score to 4 places, so re-runs are identical. Copied from the App's `Disc_Detection_App/detector.py`.

**Layout.**

```
maps/disc_detection/
    model_spec.py        THE model-specific file: version, codes, inference, selection
    app.py               pipeline wiring; no model knowledge
    app.yaml             MAP manifest and resources
    requirements.txt     baked into the image; torch/torchvision/pydicom/highdicom/fundusprep pinned
    tools/
        check_idempotency.py   re-runs reproduce the same SRs; runs inside the image, on data in Orthanc
    map_ops/             model-agnostic: per-image detector, SR writer (with boxes), output checker
```

`map_ops/` is `aireadi_laterality`'s, plus `BoxFinding` / `not_found` in `image_finding.py` and the matching
groups in `sr_builder.py`; laterality-style output is unchanged.

**Scores and labels.** The top-scoring box per structure is reported whatever its score (torchvision keeps
≥ 0.05); consumers choose their own cut-off; low scores mark hazy or unusual photos. The fovea box is a
1 disc-diameter square around VascX's fovea point, so judge the fovea by the box centre.

**SDK loader drops Optomed Aurora photos** (empty `SeriesNumber`); see `../fundus_vessels/README.md`.
