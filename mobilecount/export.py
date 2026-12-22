"""Export fixed-shape counting graphs to ONNX or Core ML."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .infer import load_model
from .geometry import MEAN, STD

class Full(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, exemplar):
        output = self.model.count(image, self.model.encode_exemplar(exemplar), include_density=False)
        return output['heatmap'], output['offset']


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, exemplar):
        return self.model.encode_exemplar(exemplar)


class Counter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, *prototypes):
        output = self.model.count(image, prototypes, include_density=False)
        return output['heatmap'], output['offset']


def export_onnx(path, model, inputs, input_names, output_names):
    import onnx
    import onnxruntime as ort

    with torch.no_grad():
        expected = model(*inputs)
        torch.onnx.export(
            model, inputs, str(path), input_names=input_names, output_names=output_names,
            opset_version=17, dynamo=False,
        )
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    actual = session.run(output_names, {name: value.numpy() for name, value in zip(input_names, inputs)})
    for got, want in zip(actual, expected):
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-3, atol=1e-4)
    print(f'{path}: ONNX Runtime parity PASS')


def export_coreml(path, model, inputs, input_names, output_names):
    import coremltools as ct

    can_predict = platform.system() == 'Darwin'
    with torch.no_grad():
        traced = torch.jit.trace(model, inputs)
        coreml_model = ct.convert(
            traced, source='pytorch', convert_to='mlprogram',
            minimum_deployment_target=ct.target.iOS15,
            compute_precision=ct.precision.FLOAT16,
            inputs=[ct.TensorType(name=n, shape=x.shape, dtype=np.float32) for n, x in zip(input_names, inputs)],
            outputs=[ct.TensorType(name=n, dtype=np.float32) for n in output_names],
            skip_model_load=not can_predict,
        )
        if can_predict:
            expected = model(*inputs)
            actual = coreml_model.predict({n: x.numpy() for n, x in zip(input_names, inputs)})
            for name, want in zip(output_names, expected):
                np.testing.assert_allclose(actual[name], want.numpy(), rtol=3e-2, atol=5e-3)
    coreml_model.save(str(path))
    status = 'Core ML parity PASS' if can_predict else 'converted; Core ML prediction requires macOS or iOS'
    print(f'{path}: {status}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', default='exports')
    parser.add_argument('--format', choices=('onnx', 'coreml'), default='onnx')
    parser.add_argument('--split', action='store_true')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    model, cfg = load_model(args.checkpoint)
    data, train = cfg['data'], cfg['train']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    image_size, exemplar_size = data['image_size'], data['exemplar_size']
    image = torch.randn(1, 3, image_size, image_size)
    exemplar = torch.randn(1, 3, exemplar_size, exemplar_size)
    prediction_names = ['heatmap_logits', 'offset']
    cases = [('mobilecount', Full(model), (image, exemplar), ['image', 'exemplar'], prediction_names)]
    if args.split:
        with torch.no_grad():
            prototypes = model.encode_exemplar(exemplar)
        prototype_names = [f'p{i + 2}' for i in range(len(prototypes))]
        cases += [
            ('exemplar_encoder', Encoder(model), (exemplar,), ['exemplar'], prototype_names),
            ('counter', Counter(model), (image, *prototypes), ['image', *prototype_names], prediction_names),
        ]
    export, suffix = (export_coreml, '.mlpackage') if args.format == 'coreml' else (export_onnx, '.onnx')
    for name, wrapper, inputs, input_names, output_names in cases:
        export(out / f'{name}{suffix}', wrapper.eval(), inputs, input_names, output_names)

    metadata = dict(
        image_size=image_size, exemplar_size=exemplar_size, layout='NCHW', color='RGB',
        mean=MEAN.tolist(), std=STD.tolist(), letterbox_rgb=[124, 116, 104], exemplar_context=.05,
        stride=model.stride, threshold=train['threshold'], peak_kernel=train['peak_kernel'],
        heatmap='logits; apply sigmoid', offset='grid-cell fraction; clamp 0..0.9999',
        count='number of decoded peaks', matching=model.matching, backbone=model.backbone_name,
    )
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
