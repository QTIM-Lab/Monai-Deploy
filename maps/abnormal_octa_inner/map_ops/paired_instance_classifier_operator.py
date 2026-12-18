"""SDK-managed TorchScript classifier for ordered multi-image samples."""
import hashlib
import logging
import torch
from monai.deploy.core import AppContext, Fragment, Operator, OperatorSpec
from map_ops.image_finding import CodedEvaluation, MultiImageFinding, NumericMeasurement


class PairedInstanceClassifierOperator(Operator):
    def __init__(self, fragment: Fragment, *args, app_context: AppContext, model_spec, batch_size=8, **kwargs):
        self._logger = logging.getLogger(__name__)
        self.input_name = 'study_selected_series_list'
        self.output_name = 'findings'
        self.model_spec = model_spec
        self.batch_size = batch_size
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.use_deterministic_algorithms(True)
        if not app_context.models:
            raise RuntimeError(f'No model at {app_context.model_path}')
        self.model = app_context.models.get(model_spec.MODEL_NAME)
        expected = getattr(model_spec, 'MODEL_SHA256', None)
        if expected:
            digest = hashlib.sha256()
            with open(self.model.path, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError(
                    f'Model file {self.model.path} has SHA-256 {digest.hexdigest()}, expected {expected}. '
                    f'New weights: update MODEL_SHA256 and bump ALGORITHM_VERSION in model_spec.py.'
                )
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input(self.input_name)
        spec.output(self.output_name)

    def compute(self, op_input, op_output, context):
        selected = op_input.receive(self.input_name) or []
        instances = [sop.get_native_sop_instance() for study in selected
                     for selection in study.selected_series for sop in selection.series.get_sop_instances()]
        pairs = self.model_spec.pair_instances(instances, self._logger)
        self._logger.info('%d selected instances; %d unambiguous pairs', len(instances), len(pairs))
        findings, errors = [], 0
        for start in range(0, len(pairs), self.batch_size):
            tensors, kept = [], []
            for pair in pairs[start:start+self.batch_size]:
                try:
                    tensors.append(self.model_spec.preprocess_pair(pair)); kept.append(pair)
                except self.model_spec.UnsupportedImage as exc:
                    self._logger.warning('unsupported pair %s: %s', pair[0].SOPInstanceUID, exc)
                except Exception as exc:
                    errors += 1
                    self._logger.warning('failed pair %s: %s', pair[0].SOPInstanceUID, exc)
            if not tensors:
                continue
            with torch.inference_mode():
                logits = self.model(torch.stack(tensors).to(self.device))
                if logits.shape != (len(kept), 2) or not torch.isfinite(logits).all():
                    raise RuntimeError('expected finite [B,2] logits from E09 TorchScript')
                # z>0 is the original inference rule; choose on logits rather than rounded probs.
                indices = logits.argmax(dim=1).cpu()
                probs = logits.double().softmax(dim=1).cpu()
            for pair, idx, p in zip(kept, indices, probs):
                idx = int(idx)
                findings.append(MultiImageFinding(sources=list(pair),
                    evaluations=[CodedEvaluation(self.model_spec.FINDING, self.model_spec.CLASSES[idx])],
                    measurements=[NumericMeasurement(self.model_spec.CONFIDENCE, round(float(p[idx]), 4), self.model_spec.UNITY)]))
        self._logger.info('scored %d/%d pairs; %d decoding errors', len(findings), len(pairs), errors)
        if errors and not findings:
            raise RuntimeError('all evaluable pairs failed; see decoder warnings')
        op_output.emit(findings, self.output_name)
