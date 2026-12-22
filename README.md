# MobileCount — Class-Agnostic Visual Object Counting

Đếm mọi loại đối tượng theo mẫu trực quan (visual exemplar counting) chạy **100% offline**, không cần text encoder hay tập lớp cố định. Chỉ cần khoanh **1–3 vật mẫu** trên ảnh (hoặc tải **1 ảnh mẫu riêng**) để đếm tất cả các vật thể cùng loại trong cảnh.

![MobileCount V4 Demo Preview](demo/preview.jpg)

> **Tải nhanh model ONNX FP16 (`55 MB`):** vào [Releases v0.1.0](https://github.com/tanphan07/MobileCount/releases/tag/v0.1.0) tải `mobilecount_fp16.onnx` + `metadata.json` vào `exports/v4_convnext_dinov3_ep15/onnx/` rồi chạy `python demo/onnx_app.py`.

---

## 1. Kiến trúc & mốc kết quả hiện tại (V4)

- **Config chủ lực:** [`configs/convnext_dinov3.yaml`](configs/convnext_dinov3.yaml)
  - Backbone: `ConvNeXt-Tiny DINOv3` (features tại stride `4 / 8 / 16`, `GroupNorm`, 128 channels)
  - Matching: `3×3` spatial Cross-Attention + Global Self-Attention + Cosine Peak Verifier
  - Head: Center heatmap + sub-pixel offset (`640×640` → `160×160`) + auxiliary density supervision lúc train
- **Các config tham chiếu:** `configs/mobilenetv4_large.yaml` (V3), `configs/mobilenetv4.yaml`, `configs/base.yaml` (MobileNetV3-Large).

### Kết quả Validation (6 datasets: MixCount, FSC-147, CoCount, FSCD-LVIS, LVIS, CLOC — `11,510` val tasks, 1-shot)

| Model | Threshold | Overall MAE | Positive MAE | Precision | Recall | Zero-FP |
|---|---:|---:|---:|---:|---:|---:|
| V3 MobileNetV4-Large (ep12) | `0.30` | `13.13` | — | `65.6%` | `44.8%` | `83.9%` |
| **V4 ConvNeXt-Tiny DINOv3 (ep15)** | **`0.30`** | **`8.73`** | **`8.75`** | **`70.5%`** | **`63.6%`** | `70.7%` |
| **V4 ConvNeXt-Tiny DINOv3 (ep15)** | **`0.35`** | **`9.66`** | — | **`78.5%`** | `56.0%` | **`32.4%`** |

Per-source MAE tốt nhất của V4: **MixCount** `4.74` (`@0.35`), **LVIS** `1.47` (`@0.30`), **FSC-147** `13.92` (`@0.25`), **CoCount** `18.09` (`@0.25`), **FSCD-LVIS** `20.00` (`@0.25`), **CLOC** `31.78` (`@0.40`).

---

## 2. Cài đặt

Yêu cầu Python 3.10+.

```bash
# Cài đủ cho train, chuẩn bị data, export và test
pip install -e '.[data,export,test]'
python -m pytest -q
```

Nếu **chỉ chạy Python Web Demo bằng ONNX** (không cần PyTorch):

```bash
pip install onnxruntime pillow numpy
```

---

## 3. Chạy Demo Web bằng Python (Pure ONNX)

Repo đã kèm sẵn **5 ảnh mẫu công nghiệp / dược phẩm / nông sản** trong [`demo/samples/`](demo/samples/):
- `01_steel_pipes.jpg` — Bó ống thép đúc công nghiệp
- `02_timber_logs.jpg` — Chồng khúc gỗ tròn công nghiệp
- `03_bricks.jpg` — Đống gạch nung xây dựng
- `04_capsules.jpg` — Viên nang dược phẩm
- `05_apples_market.jpg` — Giỏ táo siêu thị

Đặt file model ONNX + `metadata.json` vào `exports/v4_convnext_dinov3_ep15/onnx/` (export từ checkpoint theo mục 5 hoặc tải từ Release), rồi chạy:

```bash
python demo/onnx_app.py
# Hoặc chỉ định trực tiếp thư mục / file ONNX:
python demo/onnx_app.py --model-dir exports/v4_convnext_dinov3_ep15/onnx --port 8765
python demo/onnx_app.py --model path/to/mobilecount_fp16.onnx --samples demo/samples
```

Mở `http://127.0.0.1:8765` trên trình duyệt:
- Khoanh gọn **1–3 vật mẫu** trực tiếp trên ảnh (khi có `exemplar_encoder.onnx` + `counter.onnx`) hoặc tải **Ảnh mẫu riêng** để đếm sang nhiều ảnh khác.
- Kéo thanh **Ngưỡng** để lọc điểm đếm realtime.

---

## 4. Chuẩn bị dữ liệu & Training

### Smoke test nhanh trên CPU
```bash
python -m mobilecount.prepare synthetic --out data/synthetic --limit 12 --splits train validation test
python -m mobilecount.train --config configs/smoke.yaml --device cpu --threads 2
```

### Chuẩn bị dữ liệu & chống rò rỉ (dedup)
Xem danh sách nguồn & quy tắc từng bộ dữ liệu tại [`DATA_SOURCES.md`](DATA_SOURCES.md) và hướng dẫn chạy trên Google Colab (CLI + Notebook) tại [`COLAB.md`](COLAB.md).

```bash
# Ví dụ chuẩn hóa MixCount
python -m mobilecount.prepare mixcount --out data/mixcount --splits train validation test

# Loại ảnh trùng giữa train và validation/test (bắt buộc khi gộp nhiều dataset)
python -m mobilecount.prepare dedup \
  --holdout data/mixcount/validation.jsonl data/fsc147/validation.jsonl \
  --inputs data/mixcount/train.jsonl data/fsc147/train.jsonl
```

### Train, Resume & Evaluate
```bash
# Train V4
python -m mobilecount.train --config configs/convnext_dinov3.yaml --device cuda

# Resume đúng run cũ (giữ nguyên config.yaml đã lưu)
python -m mobilecount.train --config runs/mobilecount_v4_convnext_dinov3_all6/config.yaml \
  --resume runs/mobilecount_v4_convnext_dinov3_all6/last.pt --device cuda

# Đánh giá checkpoint
python -m mobilecount.train --config runs/mobilecount_v4_convnext_dinov3_all6/config.yaml \
  --resume runs/mobilecount_v4_convnext_dinov3_all6/best.pt --eval-only

# Chạy inference CLI 1 ảnh
python -m mobilecount.infer --checkpoint runs/mobilecount_v4_convnext_dinov3_all6/best.pt \
  --image demo/samples/04_capsules.jpg --box 440 650 650 735 --threshold 0.30 --output pred.jpg
```

---

## 5. Export ONNX & Core ML

```bash
# Export ONNX (full + split exemplar_encoder/counter + metadata.json + parity check)
python -m mobilecount.export \
  --checkpoint runs/mobilecount_v4_convnext_dinov3_all6/best.pt \
  --out exports/v4_convnext_dinov3_ep15/onnx --split

# Export Core ML (iOS 15+, FP16 compute)
pip install -e '.[coreml]'
python -m mobilecount.export --format coreml \
  --checkpoint runs/mobilecount_v4_convnext_dinov3_all6/best.pt \
  --out exports/ios --split
```

---

## 6. Cấu trúc thư mục

```text
├── configs/        # Cấu hình train (V4 ConvNeXt-DINOv3, V3 MobileNetV4, smoke)
├── demo/           # Pure-ONNX web demo (onnx_app.py, index.html, samples/)
├── mobilecount/    # Core package: model, losses, dataset, prepare, train, infer, export
├── notebooks/      # Notebook chuẩn bị data & train trên Google Colab
├── scripts/        # Đóng gói Colab (pack_colab.py), sinh notebook, eval per-source
├── tests/          # Unit tests (pytest)
├── COLAB.md        # Hướng dẫn kết nối Colab CLI & vận hành GPU/Drive
└── DATA_SOURCES.md # Chi tiết 6 bộ dữ liệu huấn luyện
```
