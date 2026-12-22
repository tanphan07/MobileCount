# Hướng dẫn kết nối & chạy Google Colab (`MobileCount`)

Tài liệu này mô tả quy trình thực chiến để kết nối Colab từ máy local bằng **`google-colab-cli`** (khuyên dùng cho train/resume tự động) và cách chạy bằng Notebook trên trình duyệt.

---

## 1. Cài đặt & đăng nhập Colab CLI

Dự án dùng [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (đã cài sẵn tại `~/.local/bin/colab`, v0.8.1). Nếu cài trên máy mới:

```bash
uv tool install google-colab-cli
# Kiểm tra
colab version
```

Đăng nhập OAuth2 (lần đầu hoặc khi token hết hạn):

```bash
# Bất kỳ lệnh nào như usage/sessions sẽ mở luồng OAuth2 nếu chưa đăng nhập
colab usage
colab sessions
```

Đăng xuất để đổi tài khoản Google:

```bash
colab logout
```

---

## 2. Khởi tạo, kiểm tra và tắt Runtime (tránh đốt Compute Units)

Luôn kiểm tra quota và các session đang mở **trước khi tạo VM mới** và **ngay sau khi chạy xong**:

```bash
# Xem số Compute Units (CU) còn lại và tốc độ đốt CU/giờ
colab usage

# Liệt kê tất cả session đang chạy
colab sessions
```

Tạo session mới:

```bash
# CPU runtime (dùng cho tải dữ liệu, giải nén, chuẩn bị tar — rẻ/miễn phí)
colab start -s prep

# GPU L4 runtime (khuyên dùng cho MobileCount V4 với bf16)
colab start -s train-v4 --gpu L4

# Các tùy chọn GPU khác: T4 (dùng fp16), L4 / A100 / H100 (dùng bf16)
```

Kiểm tra trạng thái và tắt session:

```bash
colab status -s train-v4
colab stop -s train-v4      # Tắt 1 session
colab stop --all            # Tắt toàn bộ session đang chạy
```

> **Lưu ý:** Không để nhiều session GPU chạy song song cho cùng 1 experiment. Trước khi tắt VM sau khi ghi file lớn lên Google Drive, **bắt buộc flush Drive** (xem mục 3).

---

## 3. Mount Google Drive & tránh mất dữ liệu DriveFS

Mount Google Drive vào `/content/drive`:

```bash
colab drivemount -s train-v4 /content/drive
```

### Xử lý lỗi hay gặp khi mount Drive
- Nếu lần đầu mở link OAuth mất >2 phút và CLI báo `ValueError: mount failed` dù bạn đã bấm cho phép trên trình duyệt, credentials thường đã đồng bộ xong — chỉ cần restart kernel rồi mount lại:

```bash
colab restart-kernel -s train-v4
colab drivemount -s train-v4 /content/drive
```

### Bắt buộc flush Drive trước khi tắt VM
DriveFS trên Colab ghi bất đồng bộ (cached trên đĩa local rồi mới đẩy lên cloud). Sau khi tạo `.tar` dữ liệu hoặc lưu xong `best.pt` / `last.pt`, **luôn chạy lệnh flush trước khi `colab stop`**:

```bash
colab exec -s train-v4 --timeout 300 <<'PY'
from google.colab import drive
drive.flush_and_unmount()
print("Drive flushed & unmounted.")
PY
```

---

## 4. Cấu trúc thư mục chuẩn trên Google Drive

```text
/content/drive/MyDrive/AI/
├── code/
│   └── mobilecount-code.zip          # Tạo bằng scripts/pack_colab.py
├── datasets/                         # Dữ liệu thô (parquet, zip)
├── processed/                        # 6 file tar đã chuẩn hóa (không nén gzip)
│   ├── mixcount-prepared.tar
│   ├── fsc147-prepared.tar
│   ├── cocount-prepared.tar
│   ├── fscd_lvis-prepared.tar
│   ├── lvis-prepared.tar
│   └── cloc-prepared.tar             # CLOC chỉ gồm train + validation
└── checkpoints/
    ├── mobilecount_v3_mnv4_large_all6/
    └── mobilecount_v4_convnext_dinov3_all6/
        ├── config.yaml
        ├── last.pt
        ├── last_backup.pt
        ├── best.pt
        ├── metrics.jsonl
        └── train.log
```

---

## 5. Đóng gói code, upload & chạy Training / Resume

### Bước 1 — Kiểm tra test local & đóng gói code
```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/build_colab_notebooks.py notebooks   # nếu có sửa generator
.venv/bin/python scripts/pack_colab.py                        # sinh dist/mobilecount-code.zip (~70 KB)
```

### Bước 2 — Upload code và script train lên VM
```bash
colab upload -s train-v4 dist/mobilecount-code.zip /content/mobilecount-v4-code.zip
colab upload -s train-v4 runs/mobilecount_v4_convnext_dinov3_all6/train_v4.sh /content/train_v4.sh
```

### Bước 3 — Chạy train / resume bằng `colab exec --timeout 0`

> **QUAN TRỌNG:** Luôn chạy tiến trình train dài trong Jupyter kernel qua **`colab exec --timeout 0`**, **KHÔNG** chạy detached `nohup ... &` qua `colab ssh` rồi thoát — Colab sẽ coi kernel đang idle và thu hồi VM giữa chừng.

```bash
colab exec -s train-v4 --timeout 0 <<'PY'
import subprocess, sys
p = subprocess.run(["bash", "/content/train_v4.sh"], check=False)
print("EXIT_CODE:", p.returncode)
sys.exit(p.returncode)
PY
```

Script [`train_v4.sh`](runs/mobilecount_v4_convnext_dinov3_all6/train_v4.sh) tự động:
1. Kiểm tra đủ 6 file `*-prepared.tar` trong Drive và giải nén 1 lần ra local SSD `/content/data`.
2. Chạy `mobilecount.prepare dedup` để loại ảnh trùng với các tập `validation`/`test`.
3. Kiểm tra khớp `config.yaml` nếu đang resume; tự sao lưu `last.pt` → `last_backup.pt` trước khi gọi `--resume`.
4. Ghi log vào `train.log` và `metrics.jsonl` trên Drive.

### Bước 4 — Theo dõi tiến độ & tải kết quả về máy local

Có thể mở 1 lệnh đọc nhanh từ terminal khác (hoặc qua `colab ssh -s train-v4`):

```bash
# Kiểm tra GPU & log qua SSH (không ảnh hưởng kernel đang train)
colab ssh -s train-v4 "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader && tail -n 20 /content/drive/MyDrive/AI/checkpoints/mobilecount_v4_convnext_dinov3_all6/train.log"

# Tải checkpoint và metrics về máy local
colab download -s train-v4 /content/drive/MyDrive/AI/checkpoints/mobilecount_v4_convnext_dinov3_all6/best.pt runs/mobilecount_v4_convnext_dinov3_all6/best.pt
colab download -s train-v4 /content/drive/MyDrive/AI/checkpoints/mobilecount_v4_convnext_dinov3_all6/metrics.jsonl runs/mobilecount_v4_convnext_dinov3_all6/metrics.jsonl
```

### Bước 5 — Flush Drive & tắt VM
Chạy lệnh `drive.flush_and_unmount()` (mục 3), sau đó:

```bash
colab stop -s train-v4
colab usage
```

---

## 6. Chạy trực tiếp bằng Notebook trên trình duyệt (tùy chọn)

Nếu muốn thao tác trên giao diện web Colab thay vì CLI:
1. Chạy `python scripts/pack_colab.py` rồi upload `dist/mobilecount-code.zip` lên `MyDrive/AI/code/`.
2. **`notebooks/colab_data.ipynb`** (CPU runtime): tải và chuẩn hóa cả 6 bộ dữ liệu thành `*-prepared.tar` trên Drive. Lưu ý:
   - `CLOC` chỉ prepare `--splits train validation` (split `test` không có exemplar bbox) và thường bị Google Drive giới hạn quota tải, cần copy thủ công zip vào Drive theo hướng dẫn trong notebook.
3. **`notebooks/colab_train.ipynb`** (GPU runtime — L4/A100 với `bf16`, T4 với `fp16`): tự giải nén tar, dedup và tự resume khi `Run all`.

---

## 7. Quy tắc vận hành bắt buộc
- **Không đổi `precision` giữa chừng** khi resume (`bf16` trên L4/A100, `fp16` trên T4, `fp32` mọi nơi). Có thể bật/tắt `compile` giữa các phiên.
- **Đổi backbone, normalization hoặc schedule** → luôn tạo `RUN_NAME` / thư mục output mới, dùng `--init-weights` nếu muốn kế thừa trọng số.
- **Tuyệt đối không dùng các thủ thuật lách giới hạn runtime của Colab.**
