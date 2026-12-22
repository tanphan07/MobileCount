"""Minimal pure-ONNX MobileCount demo server (no PyTorch dependency at inference)."""
import argparse
import base64
import io
import json
import math
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MAX_BODY_BYTES = 20 * 1024 * 1024
MIN_SCORE_RETURN = 0.05
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
HTML_PATH = Path(__file__).with_name('index.html')
DEFAULT_MODEL_DIR = Path('exports/v4_convnext_dinov3_ep15/onnx')
DEFAULT_SAMPLES_DIR = Path(__file__).with_name('samples')


def letterbox(im: Image.Image, size: int, pad_rgb: tuple[int, int, int]):
    w, h = im.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new('RGB', (size, size), pad_rgb)
    canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    return canvas, (nw / w, nh / h, left, top, nw, nh)


def to_nchw(im: Image.Image, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return ((arr - mean) / std).transpose(2, 0, 1)[None].copy()


def crop_exemplar(im: Image.Image, box, size: int, context: float, pad_rgb: tuple[int, int, int]):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    crop_box = (
        max(0, math.floor(x1 - bw * context)),
        max(0, math.floor(y1 - bh * context)),
        min(im.width, math.ceil(x2 + bw * context)),
        min(im.height, math.ceil(y2 + bh * context)),
    )
    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        raise ValueError('Exemplar box is empty')
    return letterbox(im.crop(crop_box), size, pad_rgb)[0]


def max_pool_2d(x: np.ndarray, kernel: int) -> np.ndarray:
    if kernel == 1:
        return x
    pad = kernel // 2
    padded = np.pad(x, ((pad, pad), (pad, pad)), mode='constant', constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel))
    return windows.max(axis=(-2, -1))


def decode_numpy(heatmap_logits: np.ndarray, offset: np.ndarray, meta, threshold: float, kernel: int, stride: int):
    sx, sy, left, top, nw, nh = meta
    logits = np.clip(heatmap_logits[0, 0].astype(np.float32), -40.0, 40.0)
    scores = 1.0 / (1.0 + np.exp(-logits))
    h, w = scores.shape
    ys_grid = np.arange(h, dtype=np.float32)[:, None] * stride
    xs_grid = np.arange(w, dtype=np.float32)[None, :] * stride
    valid = (xs_grid + stride > left) & (xs_grid < left + nw) & (ys_grid + stride > top) & (ys_grid < top + nh)
    scores = np.where(valid, scores, -1.0)
    peaks = max_pool_2d(scores, kernel)
    ys, xs = np.where((scores >= threshold) & (scores == peaks))
    if ys.size == 0:
        return []
    ox = np.clip(offset[0, 0, ys, xs], 0.0, 0.9999)
    oy = np.clip(offset[0, 1, ys, xs], 0.0, 0.9999)
    px = (xs + ox) * stride
    py = (ys + oy) * stride
    keep = (px >= left) & (px < left + nw) & (py >= top) & (py < top + nh)
    xs_out = (px[keep] - left) / sx
    ys_out = (py[keep] - top) / sy
    sc_out = scores[ys[keep], xs[keep]]
    order = np.argsort(-sc_out)
    return [
        {'x': round(float(xs_out[i]), 1), 'y': round(float(ys_out[i]), 1), 'score': round(float(sc_out[i]), 4)}
        for i in order
    ]


def decode_b64_image(data_url: str) -> Image.Image:
    raw = data_url.split(',', 1)[-1]
    return ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(raw)))).convert('RGB')


class OnnxCounter:
    def __init__(self, model_dir: Path, model_file: Path | None = None, threads: int = 4):
        meta_path = (model_file.parent if model_file else model_dir) / 'metadata.json'
        if not meta_path.is_file():
            raise FileNotFoundError(f'Missing metadata.json at {meta_path}')
        self.meta = json.loads(meta_path.read_text(encoding='utf-8'))
        self.mean = np.asarray(self.meta['mean'], dtype=np.float32)
        self.std = np.asarray(self.meta['std'], dtype=np.float32)
        self.pad_rgb = tuple(int(v) for v in self.meta['letterbox_rgb'])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ['CPUExecutionProvider']

        self.encoder = self.counter = self.full = None
        self.proto_names: list[str] = []
        if model_file is not None:
            if not model_file.is_file():
                raise FileNotFoundError(f'Missing ONNX model: {model_file}')
            self.full = ort.InferenceSession(str(model_file), opts, providers=providers)
            self.mode = f'{model_file.name} (1 exemplar)'
            return

        enc_path, cnt_path = model_dir / 'exemplar_encoder.onnx', model_dir / 'counter.onnx'
        fp16_path, fp32_path = model_dir / 'mobilecount_fp16.onnx', model_dir / 'mobilecount.onnx'
        if enc_path.is_file() and cnt_path.is_file():
            self.encoder = ort.InferenceSession(str(enc_path), opts, providers=providers)
            self.counter = ort.InferenceSession(str(cnt_path), opts, providers=providers)
            self.proto_names = [o.name for o in self.encoder.get_outputs()]
            self.mode = 'split (1-3 exemplars)'
        elif fp16_path.is_file():
            self.full = ort.InferenceSession(str(fp16_path), opts, providers=providers)
            self.mode = 'fp16 (1 exemplar)'
        elif fp32_path.is_file():
            self.full = ort.InferenceSession(str(fp32_path), opts, providers=providers)
            self.mode = 'fp32 (1 exemplar)'
        else:
            raise FileNotFoundError(
                f'No ONNX model found in {model_dir}. Export with: '
                'python -m mobilecount.export --checkpoint <best.pt> --out <dir> --split'
            )

    def predict(
        self,
        im: Image.Image,
        boxes: list[list[float]],
        threshold: float,
        ref_image: Image.Image | None = None,
    ):
        ex_size = int(self.meta['exemplar_size'])
        t0 = time.perf_counter()
        lb_img, lb_meta = letterbox(im, int(self.meta['image_size']), self.pad_rgb)
        img_tensor = to_nchw(lb_img, self.mean, self.std)

        if ref_image is not None:
            ex_tensors = [to_nchw(letterbox(ref_image, ex_size, self.pad_rgb)[0], self.mean, self.std)]
        else:
            if not 1 <= len(boxes) <= 3:
                raise ValueError('Khoanh 1 đến 3 vật mẫu trên ảnh (hoặc tải ảnh mẫu riêng)')
            if self.full is not None and len(boxes) > 1:
                boxes = boxes[:1]
            clean_boxes = []
            for b in boxes:
                if len(b) != 4:
                    raise ValueError('Mỗi khung mẫu phải có dạng [x1, y1, x2, y2]')
                x1, y1, x2, y2 = map(float, b)
                x1, x2 = sorted((max(0.0, min(im.width, x1)), max(0.0, min(im.width, x2))))
                y1, y2 = sorted((max(0.0, min(im.height, y1)), max(0.0, min(im.height, y2))))
                if x2 - x1 < 4 or y2 - y1 < 4:
                    raise ValueError('Khung vật mẫu quá nhỏ (tối thiểu 4×4 px)')
                clean_boxes.append([x1, y1, x2, y2])
            ctx = float(self.meta['exemplar_context'])
            ex_tensors = [
                to_nchw(crop_exemplar(im, b, ex_size, ctx, self.pad_rgb), self.mean, self.std)
                for b in clean_boxes
            ]
        t1 = time.perf_counter()

        if self.full is not None:
            heatmap, offset = self.full.run(['heatmap_logits', 'offset'], {'image': img_tensor, 'exemplar': ex_tensors[0]})
        else:
            protos = [self.encoder.run(self.proto_names, {'exemplar': ex}) for ex in ex_tensors]
            feed = {'image': img_tensor}
            for i, name in enumerate(self.proto_names):
                feed[name] = np.mean([p[i] for p in protos], axis=0)
            heatmap, offset = self.counter.run(['heatmap_logits', 'offset'], feed)
        t2 = time.perf_counter()

        points = decode_numpy(
            heatmap,
            offset,
            lb_meta,
            min(MIN_SCORE_RETURN, threshold),
            int(self.meta['peak_kernel']),
            int(self.meta['stride']),
        )
        t3 = time.perf_counter()
        return {
            'count': sum(1 for p in points if p['score'] >= threshold),
            'threshold': threshold,
            'points': points,
            'image_size': [im.width, im.height],
            'latency_ms': {
                'preprocess': round((t1 - t0) * 1000, 1),
                'onnx': round((t2 - t1) * 1000, 1),
                'decode': round((t3 - t2) * 1000, 1),
                'total': round((t3 - t0) * 1000, 1),
            },
        }


def make_handler(engine: OnnxCounter, samples: dict[str, Path]):
    html_bytes = HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path == '/api/info':
                self._send_json({
                    'backbone': engine.meta.get('backbone'),
                    'image_size': engine.meta.get('image_size'),
                    'exemplar_size': engine.meta.get('exemplar_size'),
                    'default_threshold': engine.meta.get('threshold', 0.3),
                    'mode': engine.mode,
                    'max_boxes': 1 if engine.full is not None else 3,
                    'samples': sorted(samples.keys()),
                })
                return
            if path.startswith('/samples/'):
                name = path.removeprefix('/samples/')
                target = samples.get(name)
                if target is None or not target.is_file():
                    self.send_error(404)
                    return
                data = target.read_bytes()
                ctype = mimetypes.guess_type(target.name)[0] or 'image/jpeg'
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != '/api/predict':
                self.send_error(404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > MAX_BODY_BYTES:
                    raise ValueError('Payload không hợp lệ hoặc vượt quá 20 MB')
                payload = json.loads(self.rfile.read(length))
                threshold = float(payload.get('threshold', engine.meta.get('threshold', 0.3)))
                if not 0.01 <= threshold <= 0.99:
                    raise ValueError('Ngưỡng phải nằm trong khoảng 0.01 đến 0.99')

                if payload.get('sample'):
                    sample_path = samples.get(payload['sample'])
                    if sample_path is None:
                        raise ValueError('Không tìm thấy ảnh mẫu')
                    im = ImageOps.exif_transpose(Image.open(sample_path)).convert('RGB')
                elif payload.get('image_b64'):
                    im = decode_b64_image(payload['image_b64'])
                else:
                    raise ValueError('Cần chọn ảnh mẫu hoặc tải ảnh lên')

                ref_image = decode_b64_image(payload['ref_image_b64']) if payload.get('ref_image_b64') else None
                boxes = payload.get('boxes') or []
                self._send_json(engine.predict(im, boxes, threshold, ref_image=ref_image))
            except Exception as exc:
                self._send_json({'error': str(exc)}, status=400)

        def log_message(self, fmt, *args):
            pass

    return Handler


def discover_samples(sample_dir: Path | None, limit: int = 32) -> dict[str, Path]:
    if not sample_dir or not sample_dir.is_dir():
        return {}
    files = [p for p in sorted(sample_dir.rglob('*')) if p.is_file() and p.suffix.lower() in IMAGE_EXTS][:limit]
    return {p.name: p for p in files}


def main():
    parser = argparse.ArgumentParser(description='MobileCount pure-ONNX web demo')
    parser.add_argument('--model-dir', default=str(DEFAULT_MODEL_DIR), help='Thư mục chứa ONNX + metadata.json')
    parser.add_argument('--model', default=None, help='Đường dẫn trực tiếp 1 file .onnx (tùy chọn)')
    parser.add_argument('--samples', default=str(DEFAULT_SAMPLES_DIR), help='Thư mục ảnh mẫu demo')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    engine = OnnxCounter(Path(args.model_dir), model_file=Path(args.model) if args.model else None, threads=args.threads)
    samples = discover_samples(Path(args.samples))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, samples))
    print(f'MobileCount ONNX Demo | {engine.meta.get("backbone")} | {engine.mode} | {len(samples)} ảnh mẫu')
    print(f'Mở trình duyệt: http://127.0.0.1:{args.port}')
    server.serve_forever()


if __name__ == '__main__':
    main()
