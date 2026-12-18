#!/usr/bin/env python3
"""Stage only evaluated original rows, not excluded complete-case rows.
Run externally. Input tree contains only original DICOMs, never CSV/JSON.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
import pydicom
import model_spec as spec
from cohort import cohort,pair_id,PNG_COLS


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val-csv',type=Path); p.add_argument('--val-predictions',type=Path)
    p.add_argument('--test-csv',type=Path); p.add_argument('--test-predictions',type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--check-png',action='store_true',help='verify raw and preprocessed DICOM/PNG equality')
    a=p.parse_args()
    splits=[]
    for s,c,r in [('val',a.val_csv,a.val_predictions),('test',a.test_csv,a.test_predictions)]:
        if bool(c)!=bool(r): p.error(f'Provide both --{s}-csv and --{s}-predictions')
        if c: splits.append((s,c,r))
    if not splits: p.error('Provide val and/or test CSV plus predictions')
    out=a.output_dir.resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    files={}; expected=set(); datasets={}; counts={}
    for split,c,r in splits:
        counts[split]=0
        for i,row,pred,paths,pair in cohort(c,r):
            key=pair_id(pair)
            if key in expected: raise ValueError(f'Duplicate expected pair at {split} row {i}; resolve before staging')
            expected.add(key); counts[split]+=1
            for uid,path,ds,png_col in zip(key,paths,pair,PNG_COLS):
                if uid in files and files[uid]!=path and digest(files[uid])!=digest(path):
                    raise ValueError(f'Conflicting files share SOP UID {uid}')
                files[uid]=path; datasets[uid]=ds
                if a.check_png:
                    full=pydicom.dcmread(path)
                    gray=spec.to_gray(full)
                    png=Path(row[png_col]); png=png if png.is_absolute() else c.resolve().parent/png
                    with Image.open(png) as im:
                        raw=np.array(im.convert('L'))
                        if not np.array_equal(raw,gray) or not torch.equal(spec.preprocess_pil(im),spec.preprocess(full)):
                            raise ValueError(f'DICOM/PNG pixel or tensor mismatch at {split} row {i} {png_col}')
    actual={pair_id(pair) for pair in spec.pair_instances(datasets.values())}
    if actual!=expected:
        raise ValueError(f'Staged metadata would produce wrong pairs: expected={len(expected)}, actual={len(actual)}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stage-',dir=out.parent) as tmp:
        for uid,path in files.items(): shutil.copy2(path,Path(tmp)/f'{uid}.dcm')
        out.mkdir(exist_ok=True)
        for path in Path(tmp).iterdir(): shutil.move(str(path),out/path.name)
    print(f'Staged {len(files)} DICOMs, {len(expected)} pairs, splits={counts}, PNG equality checked={a.check_png}')


if __name__=='__main__': main()
