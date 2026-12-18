"""External research-only helpers: reference CSV index -> ordered DICOM pair."""
import csv
import math
from pathlib import Path
import pydicom
import model_spec as spec

DICOM_COLS=('dicom_octasuperficial_path','dicom_octadeep_path')
PNG_COLS=('octasuperficial_path','octadeep_path')


def rows(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pair_id(pair):
    return tuple(str(ds.SOPInstanceUID) for ds in pair)


def cohort(split_csv, pred_csv):
    source=rows(split_csv); pred=rows(pred_csv)
    if not pred: raise ValueError(f'Empty predictions: {pred_csv}')
    seen_indices=set()
    for p in pred:
        i=int(p['index'])
        if i in seen_indices or not 0<=i<len(source):
            raise ValueError(f'{pred_csv}: duplicate/out-of-range original CSV index {i}')
        seen_indices.add(i)
        row=source[i]
        y=float(row['label']); cls=int(p['y_pred']); prob=float(p['p_1']); z=float(p['logit_0'])
        if y not in (0,1) or int(p['y_true'])!=y or cls not in (0,1) or not math.isfinite(prob) or not 0<=prob<=1 or not math.isfinite(z):
            raise ValueError(f'{split_csv}: invalid label/prediction at original row {i}')
        if cls != int(z>0): raise ValueError(f'{pred_csv}: y_pred disagrees with logit_0 at {i}')
        e=math.exp(-abs(z)); expected_p=1/(1+e) if z>=0 else e/(1+e)
        if not math.isclose(prob,expected_p,rel_tol=1e-7,abs_tol=1e-8):
            raise ValueError(f'{pred_csv}: p_1 disagrees with logit_0 at {i}')
        if p.get('aggregation','max')!='max': raise ValueError('Reference is not max aggregation')
        # If full original predictions are supplied, verify the global score uses six finding logits.
        cols=[f'finding_{j}_logit' for j in range(1,7)]
        if all(c in p for c in cols) and not math.isclose(z,max(float(p[c]) for c in cols),rel_tol=1e-7,abs_tol=1e-7):
            raise ValueError(f'{pred_csv}: global logit is not max finding logit at {i}')
        paths=tuple(Path(row[c]) for c in DICOM_COLS)
        if not all(q.is_absolute() and q.is_file() for q in paths):
            raise ValueError(f'{split_csv}: missing/nonabsolute DICOM path at row {i}')
        pair=tuple(pydicom.dcmread(q,stop_before_pixels=True) for q in paths)
        if tuple(spec.identify_slab(ds) for ds in pair)!=spec.SLAB_ORDER:
            raise ValueError(f'{split_csv}: DICOM columns have wrong slab types at {i}')
        if len(spec.pair_instances(pair))!=1:
            raise ValueError(f'{split_csv}: incompatible DICOM pair at row {i}')
        yield i,row,p,paths,pair
