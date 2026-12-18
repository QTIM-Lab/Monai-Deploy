"""E09 base, seed 42: metadata selection, pairing and raw [0,1] slab tensors.
No Holoscan imports. Only the two required MODEL inputs are needed at deployment.
"""
import json
import logging
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageOps
from pydicom.pixels import pixel_array
from pydicom.sr.codedict import codes
from pydicom.sr.coding import Code
from pydicom.uid import UID

ALGORITHM_NAME = 'abnormal-octa-inner'
ALGORITHM_VERSION = '1.0.0'  # Bump when weights/preprocessing/output/pairing change.
MODEL_NAME = ''
MODEL_SHA256 = 'aacd4d1a2bb28242131814dcf9e167c5d245ee4735089375b3692ff310805ba1'  # model.ts; new weights = new hash + new version
FINDING = Code('OCTA-INNER-APP', '99QTIM', 'OCTA inner retinal appearance')
CLASSES = [codes.SCT.Normal, codes.SCT.Abnormal]
CONFIDENCE = codes.DCM.Probability
UNITY = Code('1', 'UCUM', 'no units')
PROCEDURE = Code('AI-OCTA-INNER', '99QTIM', 'AI inner retinal OCTA abnormality classification')
IMAGE_SIZE = 384
SLAB_ORDER = ('superficial', 'deep')
EN_FACE_SOP = '1.2.840.10008.5.1.4.1.1.77.1.5.7'
FLOW_SOP = '1.2.840.10008.5.1.4.1.1.77.1.5.8'
SLAB_CODES = {'128308': 'superficial', '128310': 'deep'}
# Both slabs can live in the SAME series; distinguish them at instance level.
SELECTION_RULES = json.dumps({'selections': [{'name': 'octa_en_face', 'conditions': {'Modality': '^OPTENF$'}}]})


class UnsupportedImage(Exception):
    """Outside this model's supported input contract."""


def code_matches(item, value):
    return str(item.get('CodingSchemeDesignator', '')) == 'DCM' and str(item.get('CodeValue', '')) == value


def identify_slab(ds):
    if str(ds.get('Modality', '')) != 'OPTENF' or str(ds.get('SOPClassUID', '')) != EN_FACE_SOP:
        raise UnsupportedImage('not supported OCT en face SOP class')
    seq = ds.get((0x0022, 0x1615))
    seq = seq.value if seq is not None else []
    if len(seq) != 1 or str(seq[0].get('CodingSchemeDesignator', '')) != 'DCM':
        raise UnsupportedImage('missing/ambiguous Ophthalmic Image Type Code')
    slab = SLAB_CODES.get(str(seq[0].get('CodeValue', '')))
    if slab is None:
        raise UnsupportedImage('not superficial/deep flow slab')
    return slab


def required_uid(ds, keyword):
    uid = str(ds.get(keyword, '')).strip()
    if not uid or not UID(uid).is_valid:
        raise UnsupportedImage(f'missing/invalid {keyword}')
    return uid


def flow_uid(ds):
    refs = set()
    for item in ds.get('SourceImageSequence', []):
        if (str(item.get('ReferencedSOPClassUID', '')) == FLOW_SOP
                and any(code_matches(p, '128251') for p in item.get('PurposeOfReferenceCodeSequence', []))):
            refs.add(required_uid(item, 'ReferencedSOPInstanceUID'))
    if len(refs) != 1:
        raise UnsupportedImage('expected exactly one referenced flow-volume SOP UID with DCM:128251')
    return next(iter(refs))


def pairing_key(ds):
    patient = str(ds.get('PatientID', '')).strip()
    eye = str(ds.get('ImageLaterality', '')).strip().upper()
    if not patient or eye not in ('R', 'L'):
        raise UnsupportedImage('missing patient ID or unambiguous image laterality')
    # If a Series-level laterality is present, it must not contradict the image.
    if str(ds.get('Laterality', '')).strip().upper() not in ('', eye):
        raise UnsupportedImage('conflicting laterality tags')
    required_uid(ds, 'SeriesInstanceUID')
    required_uid(ds, 'SOPInstanceUID')
    return (required_uid(ds, 'StudyInstanceUID'), patient,
            str(ds.get('IssuerOfPatientID', '')).strip(), eye, flow_uid(ds))


def pair_instances(instances, logger=None):
    """Return unique ordered pairs. Ambiguous/incomplete acquisitions never scored."""
    logger = logger or logging.getLogger(__name__)
    groups = defaultdict(lambda: defaultdict(dict))
    # Detect contradictory metadata for an identical source SOP, even across groups.
    identities, conflicts = {}, set()
    for ds in instances:
        try:
            slab = identify_slab(ds)
            key = pairing_key(ds)
            sop = str(ds.SOPInstanceUID)
            signature = (key, slab, str(ds.SeriesInstanceUID), str(ds.get('FrameOfReferenceUID', '')))
            if sop in identities and identities[sop] != signature:
                conflicts.add(sop)
            identities[sop] = signature
            groups[key][slab].setdefault(sop, ds)
        except UnsupportedImage as exc:
            logger.info('skip SOP %s: %s', ds.get('SOPInstanceUID', '?'), exc)
    pairs = []
    for key, slabs in sorted(groups.items()):
        if any(len(slabs[s]) != 1 for s in SLAB_ORDER):
            logger.warning('skip flow %s eye %s: superficial=%d deep=%d', key[-1], key[-2],
                           len(slabs['superficial']), len(slabs['deep']))
            continue
        pair = tuple(next(iter(slabs[s].values())) for s in SLAB_ORDER)
        if any(str(d.SOPInstanceUID) in conflicts for d in pair):
            logger.warning('skip flow %s: conflicting duplicate SOP metadata', key[-1]); continue
        a, b = (str(d.get('FrameOfReferenceUID', '')) for d in pair)
        if a and b and a != b:
            logger.warning('skip flow %s: inconsistent FrameOfReferenceUID', key[-1]); continue
        pairs.append(pair)
    return pairs


def to_gray(ds):
    """Raw decoded intensities: no windowing, LUT, inversion, normalization or crop."""
    if (int(ds.get('SamplesPerPixel', 0)) != 1
            or str(ds.get('PhotometricInterpretation', '')) != 'MONOCHROME2'
            or int(ds.get('NumberOfFrames', 1) or 1) != 1
            or int(ds.get('BitsAllocated', 0)) != 8
            or int(ds.get('BitsStored', 0)) != 8
            or int(ds.get('PixelRepresentation', -1)) != 0):
        raise UnsupportedImage('expected single-frame unsigned 8-bit MONOCHROME2')
    arr = pixel_array(ds)  # functional form, no persistent pixel cache
    if arr.dtype != np.uint8 or arr.ndim != 2 or arr.shape != (int(ds.Rows), int(ds.Columns)):
        raise UnsupportedImage(f'unexpected pixels {arr.shape} {arr.dtype}')
    return arr


def preprocess_pil(im):
    """Exact OCTADataset(train=False) path for E09 gray images."""
    if im.mode.startswith('I;16') or im.mode in ('I', 'F'):
        raise UnsupportedImage('high-bit-depth raster requires explicit conversion')
    im = ImageOps.pad(im.convert('L'), (IMAGE_SIZE, IMAGE_SIZE),
                      method=Image.Resampling.BILINEAR, color=0)
    arr = np.array(im, dtype=np.float32) / 255.
    arr = np.repeat(arr[:, :, None], 3, axis=2)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def preprocess(ds):
    return preprocess_pil(Image.fromarray(to_gray(ds)))


def preprocess_pair(pair):
    if tuple(identify_slab(d) for d in pair) != SLAB_ORDER or pairing_key(pair[0]) != pairing_key(pair[1]):
        raise ValueError('incorrect slab pairing/order')
    return torch.stack([preprocess(d) for d in pair])
