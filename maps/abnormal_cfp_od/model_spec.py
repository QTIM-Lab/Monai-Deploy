"""Everything specific to the abnormal optic disc model. ML engineers: this is your file.

Model: Scott Kinder's ConvNeXt V2 (facebook/convnextv2-base-22k-384) binary classifier,
"abnormal_cfp_od" seed 42, model_version 1.0.0, checkpoint sha256 4506...5e4f.
Source: /scratch90/kindersc/aai/monai_application_packages/cfp_od_app/app (transforms.py,
model.py, checkpoint.py). tools/export_torchscript.py turns his checkpoint into model.ts.

The MAP's pipeline (app.py) and the shared operators (map_ops/) are model-agnostic.
Shipping a new model.ts means revisiting every constant below, in the same commit:

  ALGORITHM_VERSION  bump it; it is written into every SR.
  CLASSES            must be in the model's output index order (see export_torchscript.py:
                     the exported model outputs [0, logit], so index 1 = sigmoid(logit) > 0.5).
  preprocess         must reproduce training exactly: it is his build_eval_transform, unchanged.
  SELECTION_RULES    which series the model is allowed to see.

No Holoscan imports here, so this module can be tested on any host.
"""

import json
import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import pydicom
import torch
from albumentations.core.transforms_interface import DualTransform
from albumentations.pytorch import ToTensorV2
from pydicom.pixels import pixel_array
from pydicom.sr.codedict import codes
from pydicom.sr.coding import Code

# His runtime (inference.configure_determinism) runs full fp32, no TF32; match it.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

# --- Identity --------------------------------------------------------------------------

ALGORITHM_NAME = "abnormal-cfp-od"
ALGORITHM_VERSION = "1.0.0"  # = model_config.json model_version

# Model files: <warehouse>/model_versions/<ALGORITHM_VERSION>/<role>/<file>.ts, packaged with
# -m .../model_versions/<ALGORITHM_VERSION>. The version is picked by -m; MODEL_NAME is the role folder
# inside it ("model" when there is one; a version could hold several, e.g. quality/ + classifier/).
MODEL_NAME = "model"
# SHA-256 of that file: the MAP refuses to start on other weights (new weights = new version).
MODEL_SHA256 = "c4bc83b27f36978796752441dd16620cf057c76f33c5d3287b6dc00d5f4af284"

# --- Output: what the SR says ----------------------------------------------------------

# No verified standard code for "optic disc appearance"; private scheme. Values are SCT.
# Private CodeValues stay <= 16 chars (SH), else highdicom writes LongCodeValue instead.
FINDING = Code("OD-APPEARANCE", "99QTIM", "Optic disc appearance")

# Index order of the exported model's outputs: [0, logit] -> class_names ["normal", "abnormal"].
CLASSES = [
    codes.SCT.Normal,  # 0 -> SCT 17621005
    codes.SCT.Abnormal,  # 1 -> SCT 263654008
]

CONFIDENCE = codes.DCM.Probability  # DCM 122157; softmax([0, z]) = sigmoid, as his p_0/p_1
UNITY = Code("1", "UCUM", "no units")

PROCEDURE = Code("AI-FUNDUS-OD-ABN", "99QTIM", "AI optic disc abnormality of fundus photograph")

# --- Input: what the model may see -----------------------------------------------------

# Same as aireadi_laterality (see the comments there): anchored Modality, ImageType COLOR.
SELECTION_RULES = json.dumps(
    {
        "selections": [
            {
                "name": "colour_fundus_photograph",
                "conditions": {"Modality": "^OP$", "ImageType": ["COLOR"]},
            }
        ]
    }
)

# --- Preprocessing: his transforms.py, unchanged ----------------------------------------

IMAGE_SIZE = 384
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class UnsupportedImage(Exception):
    """An instance this model is not for (skipped quietly, not an error)."""


class RobustThresholdCrop(DualTransform):
    """Copied verbatim from cfp_od_app/app/transforms.py: crop to the fundus contour."""

    def __init__(self, threshold=20, margin=10, always_apply=False, p=1.0):
        super().__init__(p=p)
        self.threshold = threshold
        self.margin = margin

    def get_params_dependent_on_data(self, params, data):
        img = data['image']
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
        current_thresh = self.threshold
        if img.dtype == np.float32 or img.dtype == np.float64:
            if np.max(img) <= 1.0 and self.threshold > 1.0:
                current_thresh = self.threshold / 255.0
        if img.dtype == np.float32 or img.dtype == np.float64:
            mask = (gray > current_thresh).astype(np.uint8) * 255
        else:
            _, mask = cv2.threshold(gray, current_thresh, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {'crop_coords': (0, 0, h, w)}
        x, y, w_box, h_box = cv2.boundingRect(max(contours, key=cv2.contourArea))
        return {'crop_coords': (max(0, y-self.margin), max(0, x-self.margin),
                                min(h, y+h_box+self.margin), min(w, x+w_box+self.margin))}

    def apply(self, img, crop_coords=(0, 0, 0, 0), **params):
        y_min, x_min, y_max, x_max = crop_coords
        return img[y_min:y_max, x_min:x_max]

    def apply_to_mask(self, img, crop_coords=(0, 0, 0, 0), **params):
        return self.apply(img, crop_coords, **params)


# His build_eval_transform(IMAGE_SIZE, MEAN, STD).
EVAL_TRANSFORM = A.Compose([
    RobustThresholdCrop(threshold=20, margin=10),
    A.LongestMaxSize(max_size=IMAGE_SIZE),
    A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE,
                  border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
    A.Normalize(mean=MEAN, std=STD, p=1),
    ToTensorV2(),
])


def to_rgb(ds: pydicom.Dataset) -> np.ndarray:
    """Instance -> (H, W, 3) uint8, as his decode_image (pydicom 3 pixel_array, YBR -> RGB once).

    requirements.txt installs his JPEG decoder (pylibjpeg-libjpeg) to match his environment.
    """
    image_type = [str(v).upper() for v in ds.get("ImageType", [])]
    if "COLOR" not in image_type:
        raise UnsupportedImage(f"ImageType={image_type}, not a colour photograph")
    if int(ds.get("SamplesPerPixel", 1)) != 3:
        raise UnsupportedImage(f"SamplesPerPixel={ds.get('SamplesPerPixel')}, expected 3 (colour)")
    if int(ds.get("NumberOfFrames", 1) or 1) != 1:
        raise UnsupportedImage(f"NumberOfFrames={ds.get('NumberOfFrames')}, expected 1")

    arr = pixel_array(ds)  # functional form: doesn't cache ~15 MB on ds for the whole batch
    if arr.ndim != 3 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise UnsupportedImage(f"pixels {arr.shape} {arr.dtype}, expected (H, W, 3) uint8")
    return np.ascontiguousarray(arr)


def preprocess(ds: pydicom.Dataset) -> torch.Tensor:
    """Instance -> normalised (3, IMAGE_SIZE, IMAGE_SIZE) float32, as his InputDataset."""
    return EVAL_TRANSFORM(image=to_rgb(ds))["image"]
