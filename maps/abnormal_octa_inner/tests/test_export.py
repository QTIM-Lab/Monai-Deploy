"""No DICOM/SDK dependencies required for these wrapper tests."""
import sys
from pathlib import Path
import tempfile
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from export_torchscript import EXPECTED,check_config,GlobalTwoLogit,compare,equivalent_logits

class Fake(torch.nn.Module):
    def forward(self,x):
        z=x.mean((2,3,4))
        return {'binary':None,'findings':torch.cat([z,-z,z-1],dim=1)}

class ExportTests(unittest.TestCase):
    def test_config(self):
        check_config(dict(EXPECTED))
        with self.assertRaises(ValueError): check_config(dict(EXPECTED,aggregation='noisy_or'))
        with self.assertRaises(ValueError): check_config(dict(EXPECTED,slabs=list(reversed(EXPECTED['slabs']))))
    def test_logits(self):
        raw=torch.tensor([[-3,-2,-1,-4,-5,-6],[0,-1,-1,-1,-1,-1],[1,-1,-2,-3,-4,-5]],dtype=torch.float32)
        out=equivalent_logits(raw)
        self.assertEqual(out.argmax(1).tolist(),[0,0,1])
        torch.testing.assert_close(out.softmax(1)[:,1],raw.double().sigmoid().amax(1))
    def test_trace(self):
        m=Fake().eval(); wrapper=GlobalTwoLogit(m).eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as d:
            traced=torch.jit.trace(wrapper,torch.rand(2,2,3,8,8),strict=False)
            path=str(Path(d)/'model.ts'); traced.save(path); loaded=torch.jit.load(path)
            for b in (1,3,8): compare(m,loaded,torch.rand(b,2,3,8,8))

if __name__=='__main__': unittest.main()
