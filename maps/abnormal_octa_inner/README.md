# Abnormal OCTA Inner MAP — E09 base, seed 42

Research use only. Based on the final `abnormal_cfp_od` MAP supplied by your coworker. No CSV or JSON is read/written by the MAP itself. Input is an arbitrary DICOM tree; output is one linked TID 1500 Comprehensive SR per unambiguous superficial/deep acquisition. The original images are not modified or copied to the output.

## Model contract

- `E09_independent_multilabel_max_sd__base_bb1e-5_head5e-5__ds42__ts42`: two independent HF ConvNeXt-Tiny encoders, concatenated 768-d embeddings, 256-d MLP, six findings, max logit. No binary head. Only seed 42 and the confirmed config are accepted by export; no ensemble or alternative score aggregation.
- Input `[B,2,3,384,384]`, superficial first. Raw uint8 MONOCHROME2 → PIL L → `ImageOps.pad` bilinear to 384×384 → float32 /255 → replicate 3 channels. Mean/std already in network. No fundus crop, extra normalization, LUT, windowing or inversion. FP32 inference, batch 8, no TF32.
- Output `[0,max(z_j)]`, double precision after original float32 finding logits. Logit argmax gives exact `z>0` tie convention. Softmax gives equivalent sigmoid probabilities. Export tests compare eager/traced/reloaded for B=1,3,8; actual real-data parity required.
- Select series `Modality=OPTENF`; classify instances by `(0022,1615)` code DCM 128308 / 128310 and en face SOP Class `1.2.840.10008.5.1.4.1.1.77.1.5.7`. Group by study, patient ID, issuer, R/L and flow reference (SourceImageSequence, purpose DCM 128251, flow SOP Class `.5.8`). Different series are allowed; if both FrameOfReferenceUIDs exist, they must agree. Skip incomplete/ambiguous or unsupported pairs; no fallback by filename, time or eye alone. This initial contract supports the provided Topcon metadata pattern; other encodings need validation. No requirement for the underlying flow volume/outer/choriocapillaris in deployment.
- SR: private 99QTIM `OCTA-INNER-APP` concept, standard SCT Normal/Abnormal, DCM Probability of predicted class rounded to four decimals, UCUM 1. Both input SOPs in evidence, library and measurement group. Ordered pair + algorithm/version determines SR and tracking UID; study + algorithm/version determines series UID. Preliminary, unverified. Bump version for any change to model/preprocessing/pairing/output. Do not claim clinical validation or byte-identical output across hardware solely on the basis of stable UID.
- Highdicom 0.28.2 automatic image library omits en face SOP class (`_get_coded_modality` in `sr/templates.py`). We build its Image Library with public highdicom content item classes and the standard CID 29 `DCM:OPTENF` modality. Real source SOP Class/Instance UIDs are preserved. No package/SDK monkeypatch. Requires the synthetic SR test and real DICOM validation in target runtime before deployment.

## Layout

Keep files under `maps/abnormal_octa_inner/` or your own app directory. `map_ops/` is inside the app directory. Reused original `verify_outputs.py`, `instance_classifier_operator.py` unchanged; other shared modules extended. `tools/` and `tests/` are run outside the MAP. Package models separately (one file in each model subdirectory). Do not place data or weights in the application folder.

## 1. Set variables (from repository root)

```bash
INPUTDIR=/scratch90/kindersc/aai/monai_application_packages/octa_inner_app/app
APP=$INPUTDIR/abnormal_octa_inner  # adjust if you use a different layout
SRC=/scratch90/kindersc/aai/oculomics/scripts/octa_multimodal
RUN=$SRC/outputs/octa_ablations/runs/E09_independent_multilabel_max_sd__base_bb1e-5_head5e-5__ds42__ts42
CSV=/scratch90/kindersc/aai/oculomics/data/matched_withdicom_11_12_26_subset/csvs/abnormal_octa_inner/seed_42
WORK=/scratch90/kindersc/aai/monai_application_packages/octa_inner_app/work
VERSION=1.0.0   # model version; must equal ALGORITHM_VERSION in model_spec.py and the image tag
WAREHOUSE=/persist/QTIM/Active/23-0284/dashboard/Models/shadow_mode/abnormal_octa_inner/model_versions/$VERSION
MODELS=$WORK/models        # build/test from your working area
# MODELS=$WAREHOUSE        # build from the model warehouse (released model; what deployments use)
IN=$WORK/input_seed42
OUT=$WORK/output_seed42
mkdir -p "$WORK/models/model"
```

`SRC` must contain the exact original `train_octa_fusion.py` (Train 1). `RUN` must contain `best.pt`, `backbone_config/`, and original FP32 `predictions_val.csv` / `predictions_test.csv`. If necessary regenerate those with your original infer script (seed 3407, batch 8, precision fp32), not follow-up analysis exports or training-time BF16 predictions. Original CSV `index` is the pre-filter original row index, not a sequential filtered index.

## 2. Export (original working inference environment)

```bash
python "$APP/tools/export_torchscript.py" \
  --src "$SRC" --checkpoint "$RUN/best.pt" \
  --output "$WORK/models/model/model.ts" --audit-json "$WORK/export_audit.json"
```

Export always writes to your working area. Once parity (step 6) passes, release it to the warehouse:
`mkdir -p "$WAREHOUSE/model" && cp "$WORK/models/model/model.ts" "$WAREHOUSE/model/"`. Never replace a released
model.ts: new weights = new `VERSION`.

Uses saved `backbone_config` with `AutoModel.from_config`, strict `model_state_dict` load. Validates expected E09 config, encoder count, head, normalization, backbone dimensions/depths. No network, no pretrained weights download. Only load your own trusted checkpoint (pickle). Trace B=2, compare 1/3/8, serialize CPU TorchScript, reload and compare again. Actual model is not included in this source delivery. Export audit belongs outside `models/` and outside input/output. Run export under a Torch version compatible with the runtime (ideally exactly 2.13.0 as in coworker's package); if original inference uses another version, run target runtime load/inference and parity before accepting. Record the checkpoint hash for this version and do not replace model.ts under the same algorithm version.

## 3. Prepare the evaluation tree (external, original inference environment + DICOM decoders)

```bash
python "$APP/tools/prepare_dicoms.py" \
  --val-csv "$CSV/val.csv" --val-predictions "$RUN/predictions_val.csv" \
  --test-csv "$CSV/test.csv" --test-predictions "$RUN/predictions_test.csv" \
  --output-dir "$IN" --check-png
```

Uses original prediction indices to select only rows retained by training/evaluation's complete-case policy, including original four-slab requirements. Reads `dicom_octasuperficial_path` and `dicom_octadeep_path`. Copies two DICOMs per row, uniquely named by SOP UID, and rejects mismatched/ambiguous pairs before copying. `--check-png` checks raw grayscale and final tensor equality against original PNG paths (relative paths use original CSV folder, as confirmed `image_root=null`). Omit only if deliberately testing without PNGs; if mismatch, investigate before using SR parity. Staged input contains no CSV. Actual clinical deployment can use arbitrary DICOM trees directly, no staging step required. Keep all patient data and outputs out of git; source copies retain identifying metadata.

## 4. Validate and package (coworker's SDK environment)

```bash
python -m unittest discover -s "$APP/tests" -v
monai-deploy package "$APP" -c "$APP/app.yaml" -m "$MODELS" \
  -t abnormal_octa_inner:$VERSION --platform x86_64 -l INFO
```

Release build, from the warehouse (what deployments use; from the repo root, monai_deploy pyenv):

```bash
monai-deploy package maps/abnormal_octa_inner \
  -c maps/abnormal_octa_inner/app.yaml \
  -m "$WAREHOUSE" \
  -t abnormal_octa_inner:$VERSION \
  --platform x86_64 -l INFO
# -> abnormal_octa_inner-x64-workstation-dgpu-linux-amd64:$VERSION
```

`-m` is one version folder containing `model/model.ts` (`$WAREHOUSE` from step 1). `$VERSION` must equal
`ALGORITHM_VERSION` in `model_spec.py`.

Keep the working UID/GID=1000 packaging arguments from your CFP run if needed. The manifest requests 2 CPU, 1 GPU, 12 GiB RAM and 8 GiB VRAM (provisional, adjust after measuring). Runtime pins copied from the canonical CFP environment except unused Albumentations/OpenCV removed. **Pin Pillow to the exact version in the original OCTA evaluation environment**, and check Torch/Numpy/decoder versions before final parity. `Pillow>=9.1.0` is a placeholder lower bound. Install requirements in the compatible SDK environment, not blindly over the original training environment. The model and inference runtime do not need Transformers after export.

## 5. Run (fresh output directory)

```bash
mkdir -p "$OUT"
# If you own the staged files, set access for the container user without world-readable permissions.
# If user/group differs, arrange ownership/ACLs for container UID/GID 1000:1000 first.
chmod -R u+rwX,g+rX "$IN"
chmod -R u+rwX,g+rwX "$OUT"
IMAGE=abnormal_octa_inner-x64-workstation-dgpu-linux-amd64:$VERSION
# Use the actual printed image tag and accessible GPU number.
docker run --rm --gpus all --user 1000:1000 \
  -v "$IN:/var/holoscan/input:ro" -v "$OUT:/var/holoscan/output" "$IMAGE"
```

If needed use `--gpus device=3` (example only), or retain the prior working launch command. Logs are important because the canonical launcher may exit 0 despite application failure. Use fresh output folders; no completion marker by design. Each output is `<SR SOPInstanceUID>.dcm`, not a CSV.

## 6. Verify and compare externally

```bash
PYTHONPATH="$APP" python -m map_ops.verify_outputs "$IN" "$OUT"
python "$APP/tools/check_parity.py" "$IN" "$OUT" \
  "$CSV/val.csv" "$RUN/predictions_val.csv" \
  "$CSV/test.csv" "$RUN/predictions_test.csv"
```

Checker requires exactly one SR per expected ordered pair (join by two SOP UIDs, not output order), no extra reports, DICOM-only valid links, same patient/study, correct TID 1500 and deterministic SOP UID, evidence/measurement/library references to both sources, matching classification and absolute p_1 error ≤1e-4. Confidence is converted back to p_1 based on predicted class. Four-decimal rounding can change ranking near ties. The check does not imply formal DICOM IOD validation or clinical readiness. Optionally use `dciodvfy` and import one pair plus SR into your PACS/viewer. Repeat on a single pair and on a full tree to confirm idempotent UIDs and results. No model or patient data were available for local end-to-end verification of these supplied sources.
