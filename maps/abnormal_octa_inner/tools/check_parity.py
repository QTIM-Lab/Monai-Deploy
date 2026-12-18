#!/usr/bin/env python3
"""External UID-pair parity check. No CSVs are consumed by the MAP itself."""
import argparse
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pydicom
from pydicom.sr.coding import Code
from pydicom.sr.codedict import codes
from pydicom.uid import ComprehensiveSRStorage
import model_spec as spec
from map_ops.verify_outputs import verify,read_headers,referenced_sops
from map_ops.sr_builder import stable_uid
from cohort import cohort,pair_id


def walk(ds):
    for item in ds.get('ContentSequence',[]):
        yield item
        yield from walk(item)


def named(item, code):
    seq=item.get('ConceptNameCodeSequence',[])
    return bool(seq and seq[0].CodeValue==code.value and seq[0].CodingSchemeDesignator==code.scheme_designator)


def result(ds):
    items=list(walk(ds))
    cls=[i for i in items if i.get('ValueType')=='CODE' and named(i,spec.FINDING)]
    prob=[i for i in items if i.get('ValueType')=='NUM' and named(i,spec.CONFIDENCE)]
    if len(cls)!=1 or len(prob)!=1: raise ValueError('Expected exactly one classification and probability')
    code=cls[0].ConceptCodeSequence[0]
    matches=[k for k,c in enumerate(spec.CLASSES) if code.CodeValue==c.value and code.CodingSchemeDesignator==c.scheme_designator]
    if len(matches)!=1: raise ValueError('Unrecognized classification code')
    m=prob[0].MeasuredValueSequence[0]; unit=m.MeasurementUnitsCodeSequence[0]
    confidence=float(m.NumericValue)
    if unit.CodeValue!='1' or unit.CodingSchemeDesignator!='UCUM' or not math.isfinite(confidence) or not .5<=confidence<=1:
        raise ValueError('Invalid predicted-class probability')
    # Verify explicit source image content, not merely evidence membership.
    source_items=[i for i in items if i.get('ValueType')=='IMAGE' and named(i,Code('121112','DCM','Source of Measurement'))]
    # TID 1501 SourceImageForMeasurementGroup uses DCM 121112; verify that both
    # inputs also appear under IMAGE content if library items use other concept names.
    # Do not fall back to evidence only.
    refs={str(r.ReferencedSOPInstanceUID) for i in source_items for r in i.get('ReferencedSOPSequence',[])}
    if refs!=referenced_sops(ds):
        raise ValueError('Measurement group source references do not match evidence')
    libraries=[i for i in items if i.get('ValueType')=='CONTAINER' and named(i,codes.DCM.ImageLibrary)]
    if len(libraries)!=1: raise ValueError('Expected one Image Library')
    lib_refs={str(r.ReferencedSOPInstanceUID) for i in walk(libraries[0])
              if i.get('ValueType')=='IMAGE' for r in i.get('ReferencedSOPSequence',[])}
    if lib_refs!=refs: raise ValueError('Image Library source references differ')
    return matches[0], confidence if matches[0] else 1-confidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input_dir',type=Path); p.add_argument('output_dir',type=Path)
    p.add_argument('csv_predictions',nargs='+',type=Path,help='alternating original split CSV and reference predictions CSV')
    p.add_argument('--tol',type=float,default=1e-4)
    a=p.parse_args()
    if len(a.csv_predictions)%2 or not math.isfinite(a.tol) or a.tol<0: p.error('Need CSV/prediction pairs and finite nonnegative tolerance')
    report=verify(a.input_dir,a.output_dir)
    failures=list(report['violations']); expected={}; actual={}
    inputs={str(ds.SOPInstanceUID):ds for _,ds in read_headers(a.input_dir) if ds is not None and 'SOPInstanceUID' in ds}
    for c,r in zip(a.csv_predictions[::2],a.csv_predictions[1::2]):
        for i,row,pred,paths,pair in cohort(c,r):
            ordered=pair_id(pair); key=frozenset(ordered)
            if key in expected: raise ValueError('Duplicate expected SOP pair')
            expected[key]=(ordered,c.name,i,int(pred['y_pred']),float(pred['p_1']))
    for path,ds in read_headers(a.output_dir):
        try:
            if ds is None or ds.SOPClassUID!=ComprehensiveSRStorage: raise ValueError('Not Comprehensive SR')
            if str(ds.ContentTemplateSequence[0].TemplateIdentifier)!='1500': raise ValueError('Not TID 1500')
            if ds.get('VerificationFlag')!='UNVERIFIED': raise ValueError('Unexpected verification status')
            refs=frozenset(referenced_sops(ds))
            if len(refs)!=2 or refs not in expected: raise ValueError('Unexpected source SOP pair')
            if refs in actual: raise ValueError('Duplicate SR for pair')
            ordered=expected[refs][0]
            if any(uid not in inputs for uid in ordered): raise ValueError('Source not staged')
            if tuple(spec.identify_slab(inputs[uid]) for uid in ordered)!=spec.SLAB_ORDER: raise ValueError('Wrong staged slab order')
            if len(spec.pair_instances([inputs[uid] for uid in ordered]))!=1: raise ValueError('Incompatible staged slabs')
            want=stable_uid('sr',*ordered,spec.ALGORITHM_NAME,spec.ALGORITHM_VERSION)
            if str(ds.SOPInstanceUID)!=want: raise ValueError('Unexpected deterministic SR UID')
            actual[refs]=result(ds)
        except Exception as exc: failures.append(f'{path.name}: {exc}')
    worst=0.; agree=0
    for key,(_,split,i,y,p1) in expected.items():
        if key not in actual: failures.append(f'{split} row {i}: missing SR'); continue
        cls,p=actual[key]; diff=abs(p-p1); worst=max(worst,diff)
        if cls==y and diff<=a.tol: agree+=1
        else: failures.append(f'{split} row {i}: class {cls}/{y}, |dp1|={diff:.3g}')
    print(f'Expected {len(expected)} pairs; valid SRs {len(actual)}; class + probability agreement {agree}/{len(expected)}; max |dp1|={worst:.2e}')
    for error in failures[:30]: print('FAIL',error)
    print('PASS' if not failures and expected else f'FAIL ({len(failures)} violations)')
    return int(bool(failures) or not expected)


if __name__=='__main__': sys.exit(main())
