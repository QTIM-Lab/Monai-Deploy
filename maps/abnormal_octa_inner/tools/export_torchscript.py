#!/usr/bin/env python3
"""Trusted E09 base seed42 best.pt + saved backbone_config -> model.ts.
Run in original OCTA inference environment with the exact training module.
No network required. No training or model changes. Output is [0,max(z_j)].
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch import nn

EXPECTED = dict(slabs=['octasuperficial_path', 'octadeep_path'],
    model_name='facebook/convnext-tiny-224', fusion='independent',
    supervision='multilabel', aggregation='max', aux_findings=[1,2,3,4,5,6],
    finding_names=['NVE','NVD','Enlarged FAZ','Capillary Nonperfusion','Collaterals','MAs'],
    image_size=384, image_mode='gray', hidden_dim=256, dropout=0.3,
    freeze_backbone=False, backbone_lr=1e-5, head_lr=5e-5, seed=42,
    image_mean=[0.485,0.456,0.406], image_std=[0.229,0.224,0.225],
    pos_weight='none', aux_weight=0.0)


def check_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError('missing checkpoint config dictionary')
    for k, v in EXPECTED.items():
        if cfg.get(k) != v:
            raise ValueError(f'Not confirmed E09 base seed42: {k}={cfg.get(k)!r}, expected {v!r}')
    if cfg.get('global_aux_weight', 0.) != 0.:
        raise ValueError('Not original E09 training objective')


def equivalent_logits(findings):
    # Same float->double conversion as collect() and equivalent_logit() in reference.
    z = findings.float().double().amax(dim=1, keepdim=True)
    return torch.cat([torch.zeros_like(z), z], dim=1)


class GlobalTwoLogit(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, x):
        return equivalent_logits(self.model(x)['findings'])


def compare(eager, exported, x):
    raw = eager(x)
    if raw['binary'] is not None or raw['findings'].shape != (len(x), 6):
        raise ValueError('Expected six findings and no binary head')
    z = raw['findings'].float().double().amax(1)
    actual = exported(x)
    expected = torch.stack([torch.zeros_like(z), z], dim=1)
    if actual.shape != expected.shape or not torch.isfinite(actual).all():
        raise ValueError('Invalid TorchScript output')
    diff = (actual-expected).abs().max().item()
    pdiff = (actual.softmax(1)[:,1]-z.sigmoid()).abs().max().item()
    if diff > 1e-4 or pdiff > 1e-5 or not torch.equal(actual.argmax(1), (z>0).long()):
        raise RuntimeError(f'Parity failed: logits={diff:.3g}, probability={pdiff:.3g}')
    print(f'B={len(x)}: max logit diff={diff:.2e}; max probability diff={pdiff:.2e}')


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', required=True, type=Path, help='folder containing original train_octa_fusion.py')
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path, help='.../models/model/model.ts')
    p.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    p.add_argument('--audit-json', type=Path, help='optional provenance OUTSIDE packaged models tree')
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    sys.path.insert(0,str(a.src.resolve()))
    from train_octa_fusion import OCTAFusion
    from transformers import AutoConfig, AutoModel
    torch.manual_seed(3407)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    cfg=ckpt['config']; check_config(cfg)
    local=a.checkpoint.parent/'backbone_config'
    if not local.is_dir(): raise FileNotFoundError(local)
    backbone=AutoModel.from_config(AutoConfig.from_pretrained(str(local),local_files_only=True))
    if backbone.config.model_type != 'convnext' or list(backbone.config.hidden_sizes) != [96,192,384,768] or list(backbone.config.depths) != [3,3,9,3]:
        raise ValueError('Saved backbone_config is not the expected ConvNeXt-Tiny architecture')
    model=OCTAFusion(SimpleNamespace(**cfg),backbone,cfg['image_mean'],cfg['image_std'])
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    if len(model.encoders)!=2 or model.n_binary!=0 or model.n_findings!=6:
        raise ValueError('Unexpected model head or encoder count')
    if not torch.equal(model.mean.flatten(),torch.tensor(cfg['image_mean'])) or not torch.equal(model.std.flatten(),torch.tensor(cfg['image_std'])):
        raise ValueError('Normalization buffers differ from confirmed checkpoint config')
    epoch=ckpt.get('epoch'); del ckpt, backbone
    model=model.to(device).eval(); wrapped=GlobalTwoLogit(model).eval()
    def sample(n,device):
        # Valid grayscale model inputs: each slab independent, RGB channels identical.
        return torch.rand(n,2,1,384,384,device=device).repeat(1,1,3,1,1)
    with torch.no_grad():
        traced=torch.jit.trace(wrapped,sample(2,device),strict=False)
        for n in (1,3,8): compare(model,traced,sample(n,device))
        a.output.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.output.with_suffix('.ts.tmp')
        try:
            traced.cpu().save(str(tmp))
            # traced.cpu() may move parameter storage shared with the eager model.
            model.to(device).eval()
            loaded=torch.jit.load(str(tmp),map_location=device).eval()
            for n in (1,3,8): compare(model,loaded,sample(n,device))
            # Confirm CPU loading/execution also works, without asserting cross-device equality.
            if device.type!='cpu':
                model.cpu(); loaded.cpu(); compare(model,loaded,sample(1,'cpu'))
            tmp.replace(a.output)
        finally:
            tmp.unlink(missing_ok=True)
    audit=dict(checkpoint_sha256=sha256(a.checkpoint),model_ts_sha256=sha256(a.output),
        train_module_sha256=sha256(a.src/'train_octa_fusion.py'),epoch=epoch,
        algorithm='abnormal-octa-inner',version='1.0.0',torch_version=str(torch.__version__),config=cfg)
    if a.audit_json:
        a.audit_json.parent.mkdir(parents=True,exist_ok=True)
        a.audit_json.write_text(json.dumps(audit,indent=2,default=str)+'\n')
    print(f'Saved {a.output}; checkpoint sha256={audit["checkpoint_sha256"]}; model sha256={audit["model_ts_sha256"]}')


if __name__=='__main__': main()
