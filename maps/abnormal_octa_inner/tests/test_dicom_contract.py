"""Synthetic single-frame OPTENF pair: pairing, pixel preprocessing, SR references."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import generate_uid, ExplicitVRLittleEndian
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import model_spec as spec
from map_ops.image_finding import MultiImageFinding, CodedEvaluation, NumericMeasurement
from map_ops.sr_builder import build_sr
from map_ops.verify_outputs import verify, referenced_sops
from check_parity import result


def code(v,m):
    d=Dataset(); d.CodeValue=v; d.CodingSchemeDesignator='DCM'; d.CodeMeaning=m; return d


def make(slab,study,series,flow,eye='R',frame=None):
    meta=FileMetaDataset(); meta.MediaStorageSOPClassUID=spec.EN_FACE_SOP
    meta.MediaStorageSOPInstanceUID=generate_uid(); meta.TransferSyntaxUID=ExplicitVRLittleEndian
    ds=FileDataset(None,{},file_meta=meta,preamble=b'\0'*128)
    ds.SOPClassUID=meta.MediaStorageSOPClassUID; ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID=study; ds.SeriesInstanceUID=series; ds.Modality='OPTENF'; ds.ImageLaterality=eye
    ds.PatientID='TEST'; ds.PatientName='Test^Patient'; ds.PatientBirthDate=''; ds.PatientSex=''
    ds.AccessionNumber=''; ds.StudyID='1'; ds.StudyDate='20260112'; ds.StudyTime='095728'
    ds.ContentDate=ds.StudyDate; ds.ContentTime=ds.StudyTime; ds.InstanceNumber=1; ds.SeriesNumber=6
    ds.ImageType=['DERIVED','PRIMARY']; ds.Manufacturer='Topcon'
    ds.FrameOfReferenceUID=frame or generate_uid()
    ds.add_new((0x0022,0x1615),'SQ',[code('128308' if slab=='superficial' else '128310',slab)])
    ref=Dataset(); ref.ReferencedSOPClassUID=spec.FLOW_SOP; ref.ReferencedSOPInstanceUID=flow
    ref.PurposeOfReferenceCodeSequence=[code('128251','Flow image for image processing')]
    ds.SourceImageSequence=[ref]
    ds.Rows=12; ds.Columns=16; ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME2'
    ds.NumberOfFrames=1; ds.BitsAllocated=ds.BitsStored=8; ds.HighBit=7; ds.PixelRepresentation=0
    ds.PixelData=np.arange(192,dtype=np.uint8).tobytes()
    return ds

class DicomTests(unittest.TestCase):
    def setUp(self):
        self.study,self.series,self.flow,self.frame=(generate_uid() for _ in range(4))
        self.a=make('superficial',self.study,self.series,self.flow,frame=self.frame)
        self.b=make('deep',self.study,self.series,self.flow,frame=self.frame)
    def test_pairing(self):
        self.assertEqual(spec.pair_instances([self.b,self.a,self.a]),[(self.a,self.b)])
        self.assertEqual(spec.pair_instances([self.a]),[])
        other=make('deep',self.study,self.series,generate_uid(),frame=self.frame)
        self.assertEqual(spec.pair_instances([self.a,other]),[])
        duplicate=make('deep',self.study,self.series,self.flow,frame=self.frame)
        self.assertEqual(spec.pair_instances([self.a,self.b,duplicate]),[])
        self.b.ImageLaterality='L'; self.assertEqual(spec.pair_instances([self.a,self.b]),[])
    def test_preprocessing(self):
        x=spec.preprocess_pair((self.a,self.b))
        self.assertEqual(tuple(x.shape),(2,3,384,384)); self.assertEqual(x.dtype,torch.float32)
        raw=np.arange(192,dtype=np.uint8).reshape(12,16)
        rgb=np.repeat(raw[:,:,None],3,axis=2)
        self.assertTrue(torch.equal(x[0],spec.preprocess_pil(Image.fromarray(rgb))))
    def test_sr(self):
        f=MultiImageFinding([self.a,self.b],[CodedEvaluation(spec.FINDING,spec.CLASSES[1])],
                            [NumericMeasurement(spec.CONFIDENCE,.9234,spec.UNITY)])
        kw=dict(algorithm_name=spec.ALGORITHM_NAME,algorithm_version=spec.ALGORITHM_VERSION,
                manufacturer='QTIM',series_description='Research',procedure_reported=spec.PROCEDURE)
        sr=build_sr(f,**kw); sr2=build_sr(f,**kw)
        self.assertEqual(sr.SOPInstanceUID,sr2.SOPInstanceUID)
        self.assertEqual(sr.StudyInstanceUID,self.study)
        self.assertEqual(referenced_sops(sr),{self.a.SOPInstanceUID,self.b.SOPInstanceUID})
        with tempfile.TemporaryDirectory() as d:
            inp=Path(d)/'input'; out=Path(d)/'output'; inp.mkdir(); out.mkdir()
            self.a.save_as(inp/'s.dcm',enforce_file_format=True); self.b.save_as(inp/'d.dcm',enforce_file_format=True)
            sr.save_as(out/'sr.dcm',enforce_file_format=True)
            self.assertEqual(verify(inp,out)['violations'],[])
            self.assertEqual(result(pydicom.dcmread(out/'sr.dcm')),(1,.9234))

if __name__=='__main__': unittest.main()
