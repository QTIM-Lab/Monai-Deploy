"""Export the abnormal optic disc checkpoint to the MAP's model.ts. Run once per new checkpoint.

Runs where his code runs (it needs transformers): inside his own image, e.g.

    SRC=/scratch90/kindersc/aai/monai_application_packages/cfp_od_app/app
    OUT=Abnormal_CFP_OD_App/models/model
    docker run --rm --gpus all --entrypoint python3 \
      -v $SRC:/src:ro -v $PWD/maps/abnormal_cfp_od/tools:/tools:ro -v $PWD/$OUT:/out \
      abnormal-cfp-od-convnextv2-seed42-x64-workstation-dgpu-linux-amd64:1.1.0 \
      /tools/export_torchscript.py /src /src/models/convnext_seed42 /out/model.ts

His load_bundle checks the checkpoint sha256 and every config field against model_config.json.
The exported module outputs [0, logit] per image, so the MAP's softmax gives his sigmoid
probabilities and argmax gives his y_pred (logit > 0). Eager and traced outputs are compared
before saving.
"""

import sys

import torch
from torch import nn


class TwoLogit(nn.Module):
    """(B, 1) binary logit -> (B, 2) [0, z]: softmax = [1 - sigmoid(z), sigmoid(z)]."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x)
        return torch.cat([torch.zeros_like(z), z], dim=1)


def main(src, model_root, out):
    sys.path.insert(0, src)
    from checkpoint import load_bundle

    model, cfg = load_bundle(model_root)
    assert cfg["binary"] and cfg["class_names"] == ["normal", "abnormal"], cfg
    size = cfg["image_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapped = TwoLogit(model).to(device).eval()

    torch.manual_seed(0)
    example = torch.randn(2, 3, size, size, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example, strict=False)
        check = torch.randn(3, 3, size, size, device=device)
        diff = (traced(check) - wrapped(check)).abs().max().item()
    print(f"traced vs eager max |diff| = {diff:.2e}")
    if diff > 1e-4:
        sys.exit("traced model disagrees with eager; not saving")
    traced.cpu().save(out)
    print(f"saved {out} (sha256 of checkpoint {cfg['checkpoint_sha256']})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
