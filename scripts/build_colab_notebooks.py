"""Regenerate notebooks/colab_train.ipynb and notebooks/colab_data.ipynb: python scripts/build_colab_notebooks.py notebooks"""
import json, os, sys

def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))

DATASET_TABLE = r'''
| Bộ | Nguồn | Dung lượng tải | Ghi chú |
|---|---|---|---|
| `mixcount` | Hugging Face `CorentinDumery/MixCount` | ~13 GB | CC BY 4.0; nhiều loại trong một ảnh |
| `fsc147` | Hugging Face `isentropic/FSC147` (bản sao) | ~0,25 GB | một loại mỗi ảnh; quyền dùng ảnh chưa rõ |
| `cocount` | Hugging Face `BBVisual/CoCount-train` | ~2,7 GB | cặp loại "đếm A, không đếm B"; không ghi giấy phép |
| `fscd_lvis` | Hugging Face `ChipmunkG4/FSCD-147_FSCD-LVIS_temp` (bản sao của người khác) | ~6,3 GB | link gốc của tác giả đã 404; điều khoản gốc: chỉ nghiên cứu, cấm phân phối lại |
| `lvis` | annotation LVIS v1 + ảnh COCO 2017 | ~20 GB | annotation CC BY 4.0; ảnh theo điều khoản Flickr |
| `cloc` | Google Drive của tác giả Count Anything | ~40 GB | chỉ phần ảnh được phép phát hành (chủ yếu ảnh vệ tinh, đám đông) |

Nếu đã có sẵn file `FSCD_LVIS.zip` (từ tác giả) trong `MyDrive/AI/datasets/FSCD_LVIS/`, notebook dùng file đó thay cho bản sao.

**CLOC** được tải tự động bằng `gdown`. Nếu Google báo quá lượt tải, mở https://drive.google.com/drive/folders/1jt_CLqfQRVV9Vzll2Aqlf1tQNbWbezSe, tạo bản sao `cloc_annotations_v1.1.zip` và `cloc_augmented.zip` vào `MyDrive/AI/datasets/CLOC/`, rồi chạy lại.
'''

def settings(for_training):
    return code(r'''
# ===== CẤU HÌNH — chỉ cần sửa ô này =====
DATASETS = ['mixcount', 'fsc147', 'cocount', 'fscd_lvis', 'lvis', 'cloc']  # ['synthetic'] = smoke test
LIMIT = None                  # vd 200 = mỗi split chỉ lấy 200 ảnh để thử nhanh; None = toàn bộ
LVIS_MAX_VAL = 1000           # LVIS val có ~10k ảnh hợp lệ: chỉ lấy tập con cố định để validation không quá lâu
RUN_NAME = 'mobilecount_v4_convnext_dinov3_all6'  # giữ nguyên để resume, dùng tên mới khi đổi backbone/dữ liệu
MODEL_CONFIG = 'configs/convnext_dinov3.yaml'  # chỉ áp dụng khi tạo run mới
PRECISION = 'bf16'            # 'bf16' nhanh nhất trên L4/A100, ổn định (không cần loss scaling); T4 không hỗ trợ
                              # 'fp32' = full precision, chạy mọi GPU; 'fp16' cho T4
COMPILE = True                # torch.compile + channels_last: nhanh hơn, mất vài phút compile đầu phiên (đổi được giữa các phiên)
BATCH_SIZE = 16               # cố định suốt một run (resume kiểm tra)
EPOCHS = 15                   # cố định suốt một run (resume kiểm tra)
WARMUP_EPOCHS = 1             # dùng khi tạo run mới
CHECKPOINT_STEPS = 250        # ghi last.pt lên Drive mỗi N step (đổi được giữa các phiên)
SESSION_MAX_STEPS = None      # vd 20000 = phiên này dừng sau thêm 20k step (để kiểm soát compute unit)
RUN_TESTS = True              # chạy pytest sau khi cài (vài giây)

DRIVE_ROOT = '/content/drive/MyDrive/AI'
CODE_ZIP = f'{DRIVE_ROOT}/code/mobilecount-code.zip'  # zip tạo bởi scripts/pack_colab.py
GIT_URL = ''                  # nếu code nằm trên git thì điền URL để clone thay cho zip
FOR_TRAINING = __FOR_TRAINING__  # do notebook đặt: True = giải nén dữ liệu ra ổ local để train

# ----- đường dẫn suy ra, không cần sửa -----
from pathlib import Path
KNOWN = ('synthetic', 'mixcount', 'fsc147', 'cocount', 'fscd_lvis', 'lvis', 'cloc')
assert set(DATASETS) <= set(KNOWN) and PRECISION in ('fp16', 'bf16', 'fp32'), 'DATASETS hoặc PRECISION không hợp lệ'
SMOKE = DATASETS == ['synthetic']
CONTENT = Path('/content'); REPO = CONTENT / 'mobilecount'; DATA_ROOT = CONTENT / 'data'; RAW_LOCAL = CONTENT / 'raw'
RAW_DRIVE = Path(DRIVE_ROOT) / 'datasets'; PROCESSED = Path(DRIVE_ROOT) / 'processed'
tag = lambda name: name if not LIMIT or name == 'synthetic' else f'{name}_n{LIMIT}'
RUN_DIR = CONTENT / 'runs' / 'smoke' if SMOKE else Path(DRIVE_ROOT) / 'checkpoints' / RUN_NAME
'''.replace('__FOR_TRAINING__', repr(for_training)))

ENV = code(r'''
import os, sys, shutil, subprocess
import torch

def run(cmd, log=None, every=1):
    """Chạy lệnh shell, in output trực tiếp.
    log: ghi toàn bộ output vào file; every: chỉ in 1/N dòng tiến độ 'epoch=' để output của ô không phình to."""
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, text=True, bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED='1'),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    f = open(log, 'a') if log else None
    n = 0
    try:
        for line in p.stdout:
            if f: f.write(line); f.flush()
            if line.startswith('epoch='):
                n += 1
                if (n - 1) % every: continue
            print(line, end='', flush=True)
    except KeyboardInterrupt:
        p.terminate(); p.wait()
        print('\n⏹ Đã dừng. Chạy lại sẽ tiếp tục từ chỗ đã lưu.')
        raise
    finally:
        if f: f.close()
    if p.wait(): raise RuntimeError(f'Lệnh lỗi (exit {p.returncode}): {cmd}')

gib = lambda b: f'{b / 2**30:.0f} GiB'
print('Python', sys.version.split()[0], '| torch', torch.__version__)
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(); prop = torch.cuda.get_device_properties(0)
    print(f'GPU: {prop.name} | VRAM {gib(prop.total_memory)} | compute {cap[0]}.{cap[1]} | bf16 gốc: {cap[0] >= 8}')
else:
    print('Runtime CPU (không có GPU): dùng để tải và chuẩn bị dữ liệu. Train cần GPU.')
print('CPU:', os.cpu_count(), 'core | RAM:', gib(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')),
      '| ổ local trống:', gib(shutil.disk_usage(CONTENT).free))

from google.colab import drive
if not os.path.isdir('/content/drive/MyDrive'):  # đã mount sẵn nếu dùng `colab drivemount` từ Colab CLI
    drive.mount('/content/drive')
Path(DRIVE_ROOT).mkdir(parents=True, exist_ok=True)
print('Drive trống:', gib(shutil.disk_usage(DRIVE_ROOT).free))
''')

CODE = code(r'''
import zipfile
os.chdir(CONTENT)
if REPO.exists(): shutil.rmtree(REPO)  # luôn dùng bản code mới nhất; data và checkpoint nằm chỗ khác
if GIT_URL:
    run(f'git clone --depth 1 {GIT_URL} {REPO}')
else:
    if not Path(CODE_ZIP).is_file():
        raise FileNotFoundError(f'Không thấy {CODE_ZIP}. Trên máy local chạy `python scripts/pack_colab.py` '
                                'rồi upload dist/mobilecount-code.zip lên đúng đường dẫn này.')
    with zipfile.ZipFile(CODE_ZIP) as z: z.extractall(CONTENT)
if not (REPO / 'pyproject.toml').is_file(): raise FileNotFoundError(f'{REPO}/pyproject.toml không tồn tại')
os.chdir(REPO)
# torch/torchvision có sẵn trên Colab nên pip không cài lại; cảnh báo xung đột phiên bản của pip thường vô hại
run("pip install -q -e '.[data,export,test]'")
if RUN_TESTS: run('python -m pytest -q')
''')

DATA_MD = md(r'''
## 3. Dữ liệu
Với mỗi bộ trong `DATASETS`:
- Có file `MyDrive/AI/processed/<bộ>-prepared.tar` trên Drive → bỏ qua (notebook train sẽ giải nén file này ra ổ local).
- Chưa có → tải bản gốc **thẳng vào** `MyDrive/AI/datasets/<Bộ>/` → copy sang ổ local → chuyển sang JPEG + JSONL → đóng gói thành một file `.tar` trên Drive.
  Riêng FSC147 (khoảng 6 nghìn ảnh nhỏ) được tải về ổ local, vì ghi hàng nghìn file nhỏ vào Drive rất chậm; bản đã chuẩn bị của nó vẫn được lưu lên Drive.
- Tải bị ngắt giữa chừng: chạy lại, các file đã tải xong sẽ được bỏ qua.
- Một bộ bị lỗi không làm dừng các bộ khác; lỗi được tổng hợp ở cuối ô.
- Để tránh tốn compute unit, notebook **không tải dữ liệu khi đang ở runtime GPU**.
''')

DATA_DEFS = code(r'''
from huggingface_hub import snapshot_download
lim = f'--limit {LIMIT}' if LIMIT else ''
P = 'python -m mobilecount.prepare'

def to_local(src, name):
    """Copy một thư mục trên Drive sang ổ local: đọc ở local nhanh hơn nhiều so với đọc trực tiếp từ Drive."""
    dst = RAW_LOCAL / name; dst.mkdir(parents=True, exist_ok=True)
    run(f'rsync -ah --info=progress2 --exclude .cache --exclude "*.part" "{src}/" "{dst}/"'); return dst

def curl_to(url, dest):
    """Tải thẳng vào Drive, tiếp tục được nếu bị ngắt (file .part)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file(): print('✓ đã có trên Drive:', dest.name); return
    part = dest.with_name(dest.name + '.part')
    run(f'curl -L --fail --retry 5 -C - -o "{part}" "{url}"'); os.replace(part, dest)

def find_zip(folder, pattern):
    hits = sorted(folder.glob(f'*{pattern}*.zip')) if folder.is_dir() else []
    return hits[0] if hits else None

def gdrive_to(file_id, folder, name):
    """File công khai trên Google Drive → Drive của bạn. Trả về None nếu Google chặn (quá lượt tải)."""
    folder.mkdir(parents=True, exist_ok=True)
    if (hit := find_zip(folder, name.removesuffix('.zip'))): print('✓ đã có trên Drive:', hit.name); return hit
    try: run(f'gdown --continue -O "{folder / name}.part" {file_id}')
    except RuntimeError: return None
    os.replace(folder / f'{name}.part', folder / name); return folder / name

def prep_mixcount(out):
    if LIMIT:  # tập con: stream trực tiếp từ Hugging Face, không tải cả 13 GB
        run(f'{P} mixcount --out {out} --splits train validation test {lim}'); return True
    raw = RAW_DRIVE / 'MixCount'
    snapshot_download(repo_id='CorentinDumery/MixCount', repo_type='dataset',
                      allow_patterns=['parquet_data/*.parquet', 'README.md'], local_dir=raw, max_workers=8)
    run(f'{P} mixcount --parquet {to_local(raw, "MixCount")} --out {out} --splits train validation test'); return True

def prep_fsc147(out):
    loc = RAW_LOCAL / 'FSC147'
    snapshot_download(repo_id='isentropic/FSC147', repo_type='dataset', local_dir=loc, max_workers=16,
                      allow_patterns=['images_384_VarV2/*', '*.json', 'ImageClasses_FSC147.txt'])
    run(f'{P} fsc147 --out {out} --images {loc}/images_384_VarV2 --annotations {loc}/annotation_FSC147_384.json '
        f'--split-file {loc}/Train_Test_Val_FSC_147.json --classes {loc}/ImageClasses_FSC147.txt --splits train validation test {lim}')
    return True

def prep_cocount(out):
    raw = RAW_DRIVE / 'CoCount'
    snapshot_download(repo_id='BBVisual/CoCount-train', repo_type='dataset',
                      allow_patterns=['data/*.parquet', 'README.md'], local_dir=raw, max_workers=8)
    run(f'{P} cocount --parquet {to_local(raw, "CoCount")} --out {out} --splits train validation {lim}'); return True

def prep_fscd_lvis(out):
    z = find_zip(RAW_DRIVE / 'FSCD_LVIS', 'FSCD_LVIS')
    if not z:
        # Link Google Drive của tác giả đã 404: dùng bản sao trên Hugging Face (đã được chấp nhận cho mục đích nghiên cứu)
        from huggingface_hub import hf_hub_download
        z = Path(hf_hub_download('ChipmunkG4/FSCD-147_FSCD-LVIS_temp', 'FSCD_LVIS.zip', repo_type='dataset',
                                 local_dir=RAW_DRIVE / 'FSCD_LVIS'))
    loc = RAW_LOCAL / 'FSCD_LVIS'; loc.mkdir(parents=True, exist_ok=True)
    run(f'rsync -ah --info=progress2 "{z}" "{loc}/FSCD_LVIS.zip"')
    run(f'{P} fscd_lvis --zip {loc}/FSCD_LVIS.zip --out {out} --splits train validation test {lim}'); return True

def prep_lvis(out):
    raw = RAW_DRIVE / 'LVIS'
    for name, url in [('lvis_v1_train.json.zip', 'https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip'),
                      ('lvis_v1_val.json.zip', 'https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip'),
                      ('val2017.zip', 'http://images.cocodataset.org/zips/val2017.zip'),
                      ('train2017.zip', 'http://images.cocodataset.org/zips/train2017.zip')]:
        curl_to(url, raw / name)
    loc = to_local(raw, 'LVIS')
    run(f'{P} lvis --annotations {loc} --images {loc}/train2017.zip {loc}/val2017.zip --out {out} '
        f'--splits train validation --max-val {LVIS_MAX_VAL} {lim}'); return True

def prep_cloc(out):
    raw = RAW_DRIVE / 'CLOC'
    a = gdrive_to('1FEr5jo3obmj7u8fYv9zOqSvlt4jTFRUo', raw, 'cloc_annotations_v1.1.zip')
    b = gdrive_to('1k42zmA3uXmTSnoxUJRrnepB_I8_vCsFz', raw, 'cloc_augmented.zip')
    if not (a and b):
        print(f'⚠ Google chặn tải CLOC tự động: tạo bản sao hai file zip vào {raw} (xem đầu notebook) rồi chạy lại. Bỏ qua.')
        return False
    loc = to_local(raw, 'CLOC')
    run(f'{P} cloc --annotations {loc}/{a.name} --images {loc}/{b.name} --out {out} --splits train validation {lim}')
    return True

PREP = dict(mixcount=prep_mixcount, fsc147=prep_fsc147, cocount=prep_cocount, fscd_lvis=prep_fscd_lvis, lvis=prep_lvis, cloc=prep_cloc)
''')

DATA_LOOP = code(r'''
def ready(d): return all((d / f'{s}.jsonl').is_file() for s in ('train', 'validation'))

if FOR_TRAINING and torch.cuda.is_available():
    missing = [
        name for name in DATASETS
        if name != 'synthetic' and not (LIMIT and name == 'mixcount')
        and not ready(DATA_ROOT / tag(name))
        and not (PROCESSED / f'{tag(name)}-prepared.tar').is_file()
    ]
    if missing:
        raise RuntimeError(f'Chưa có dữ liệu đã chuẩn bị cho: {", ".join(missing)}. '
                           'Chạy notebook colab_data.ipynb trên CPU với cùng DATASETS trước.')

AVAILABLE, SKIPPED, FAILED = [], [], {}
for name in DATASETS:
    t = tag(name); d = DATA_ROOT / t; tar = PROCESSED / f'{t}-prepared.tar'
    if ready(d):
        print(f'✓ {name}: đã có trên ổ local'); AVAILABLE.append(name); continue
    if name == 'synthetic':
        run(f'python -m mobilecount.prepare synthetic --out {d} --limit 200 --splits train validation test'); AVAILABLE.append(name); continue
    if tar.is_file():
        if FOR_TRAINING:
            print(f'Giải nén {tar.name} → ổ local'); DATA_ROOT.mkdir(parents=True, exist_ok=True)
            run(f'tar -xf "{tar}" -C "{DATA_ROOT}"'); AVAILABLE.append(name)
        else:
            print(f'✓ {name}: đã có trên Drive ({tar.name}, {gib(tar.stat().st_size)})'); AVAILABLE.append(name)
        continue
    if torch.cuda.is_available() and not (LIMIT and name == 'mixcount'):
        raise RuntimeError(f'Drive chưa có dữ liệu {name}, mà runtime này đang dùng GPU (tốn compute unit). '
                           'Mở notebooks/colab_data.ipynb với runtime CPU để tải dữ liệu trước, xong mới quay lại train.')
    print(f'\n===== {name}: tải + chuẩn bị (ổ local trống {gib(shutil.disk_usage(CONTENT).free)}) =====')
    try:
        ok = PREP[name](d)
    except Exception as e:
        FAILED[name] = repr(e); print(f'✗ {name} lỗi: {e!r}'); shutil.rmtree(d, ignore_errors=True); ok = False
    finally:
        shutil.rmtree(RAW_LOCAL, ignore_errors=True)  # giải phóng ổ cho bộ tiếp theo
    if not ok:
        if name not in FAILED: SKIPPED.append(name)
        continue
    # Một file tar không nén (JPEG đã nén sẵn); ghi tạm rồi đổi tên để không để lại file dở dang
    PROCESSED.mkdir(parents=True, exist_ok=True); tmp = tar.with_suffix('.tar.tmp')
    run(f'tar -cf "{tmp}" -C "{DATA_ROOT}" {t}'); os.replace(tmp, tar)
    print(f'✓ {name}: đã ghi {tar} ({gib(tar.stat().st_size)}); Drive upload ở nền'); AVAILABLE.append(name)
    if not FOR_TRAINING: shutil.rmtree(d)  # notebook dữ liệu không cần giữ bản local

if not FOR_TRAINING:
    # Chờ Drive upload xong mọi file vừa ghi trước khi runtime có thể bị tắt (tháo Drive ra, không mount lại)
    print('Đang chờ Drive upload xong ...'); drive.flush_and_unmount(); print('✓ Drive đã đồng bộ xong')
print('\n===== Tổng kết =====')
print('Sẵn sàng:', AVAILABLE or '-')
if SKIPPED: print('Bỏ qua (cần lấy bằng tay, xem đầu notebook):', SKIPPED)
if FAILED:
    for k, v in FAILED.items(): print(f'Lỗi {k}: {v}')
    raise RuntimeError(f'{len(FAILED)} bộ dữ liệu bị lỗi (xem output phía trên). Sửa rồi chạy lại: các bộ đã xong sẽ được bỏ qua.')
''')

CONFIG_MD = md(r'''
## 4. Config của run
- Lọc trùng ảnh giữa các bộ: LVIS và FSCD-LVIS cùng lấy ảnh từ COCO, nên ảnh train nào trùng với ảnh validation/test của bất kỳ bộ nào sẽ bị bỏ khỏi train.
- Run mới dùng `MODEL_CONFIG`. Config được lưu cạnh checkpoint trên Drive và dùng lại khi resume. Đặt `RUN_NAME` mới khi đổi backbone, danh sách `DATASETS`, epochs, batch size, learning rate hoặc precision.
''')

CONFIG = code(r'''
import yaml
if not DATASETS: raise RuntimeError('Chọn ít nhất một bộ trong DATASETS.')
missing = sorted(set(DATASETS) - set(AVAILABLE))
if missing: raise RuntimeError(f'Chưa có đủ dữ liệu để train: {", ".join(missing)}.')
dirs = [DATA_ROOT / tag(n) for n in AVAILABLE]
holdout = [str(p) for d in dirs for p in (d / 'validation.jsonl', d / 'test.jsonl') if p.is_file()]
run(f'python -m mobilecount.prepare dedup --holdout {" ".join(holdout)} --inputs {" ".join(str(d / "train.jsonl") for d in dirs)}')
TRAIN_FILES = [str(d / 'train.dedup.jsonl') for d in dirs]; VAL_FILES = [str(d / 'validation.jsonl') for d in dirs]
run(f'python -m mobilecount.audit --train {" ".join(TRAIN_FILES)} --val {" ".join(VAL_FILES)}')

if SMOKE and RUN_DIR.exists(): shutil.rmtree(RUN_DIR)  # smoke test luôn chạy từ đầu
RUN_DIR.mkdir(parents=True, exist_ok=True)
cfg_path = RUN_DIR / 'config.yaml'
if cfg_path.is_file():
    cfg = yaml.safe_load(cfg_path.read_text())
    print('↻ Dùng lại config của run:', cfg_path)
    if cfg['data']['train'] != TRAIN_FILES or cfg['data']['val'] != VAL_FILES:
        raise RuntimeError(f'Run "{RUN_NAME}" bắt đầu với dữ liệu {cfg["data"]["train"]}, khác dữ liệu hiện có. '
                           'Dùng lại đúng DATASETS cũ, hoặc đặt RUN_NAME mới để train run mới.')
else:
    base = 'configs/smoke.yaml' if SMOKE else MODEL_CONFIG
    cfg = yaml.safe_load(Path(base).read_text())
    cfg['data']['train'], cfg['data']['val'] = TRAIN_FILES, VAL_FILES
    cfg['train']['precision'] = PRECISION
    if not SMOKE: cfg['train'].update(batch_size=BATCH_SIZE, epochs=EPOCHS, warmup_epochs=WARMUP_EPOCHS)
    print('✚ Config mới từ', base)
# Các giá trị train.py không kiểm tra khi resume, nên cập nhật được mỗi phiên:
cfg['train']['output'] = str(RUN_DIR)
cfg['train']['workers'] = max(2, min(8, os.cpu_count() or 2))
if not SMOKE: cfg['train']['checkpoint_steps'] = CHECKPOINT_STEPS
cfg['train'].update(compile=COMPILE, channels_last=COMPILE)
if torch.cuda.is_available() and cfg['train']['precision'] == 'bf16' and torch.cuda.get_device_capability()[0] < 8:
    raise RuntimeError('Run này dùng bf16 nhưng GPU hiện tại (T4) không hỗ trợ. Đổi runtime sang L4/A100, '
                       'hoặc đặt RUN_NAME mới với PRECISION = "fp16".')
cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(cfg_path.read_text())
''')

TRAIN_MD = md(r'''
## 5. Train (tự resume)
- Log đầy đủ nằm ở `RUN_DIR/train.log`; ô này chỉ in mỗi 200 step một lần và kết quả validation sau mỗi epoch.
- Ước lượng thời gian một epoch ≈ `số ảnh train / samples/s` giây, cộng thời gian validation. Số ảnh train của từng bộ được in ở bước lọc trùng phía trên.
- Theo dõi GPU: mở **Terminal** (biểu tượng ở góc dưới bên trái) và chạy `watch -n2 nvidia-smi`. Nếu GPU-Util thấp, nút thắt là CPU giải nén ảnh: bật High-RAM hoặc chọn GPU có nhiều CPU hơn.
- Bấm **Stop** an toàn: lần sau resume từ checkpoint gần nhất (mất tối đa `CHECKPOINT_STEPS` step).
''')

TRAIN = code(r'''
if not torch.cuda.is_available():
    raise RuntimeError('Không có GPU: Runtime → Change runtime type → GPU (L4), rồi Run all.')
last, backup = RUN_DIR / 'last.pt', RUN_DIR / 'last_backup.pt'
cmd = f'python -m mobilecount.train --config "{cfg_path}" --output "{RUN_DIR}"'
step, done = 0, False
if last.is_file():
    try:
        ck = torch.load(last, map_location='cpu', weights_only=False)
    except Exception as e:  # last.pt hỏng do mất kết nối đúng lúc ghi
        if not backup.is_file(): raise
        print(f'⚠ last.pt lỗi ({e}); dùng last_backup.pt'); shutil.copy2(backup, last)
        ck = torch.load(last, map_location='cpu', weights_only=False)
    step, epoch, best = ck['step'], ck['epoch'], ck['best']; del ck
    done = epoch >= cfg['train']['epochs']
    print(f'↻ Resume: epoch {epoch}/{cfg["train"]["epochs"]}, step {step}, best val MAE {best:.3f}')
    shutil.copy2(last, backup)
    cmd += f' --resume "{last}"'
if done:
    print('✅ Run đã train xong. Xem metric và đánh giá ở các ô dưới.')
else:
    if SESSION_MAX_STEPS and not SMOKE: cmd += f' --max-steps {step + SESSION_MAX_STEPS}'
    run(cmd, log=RUN_DIR / 'train.log', every=10)
''')

METRICS = code(r'''
import json
import matplotlib.pyplot as plt
mpath = RUN_DIR / 'metrics.jsonl'
rows = {}
if mpath.is_file():
    for line in mpath.read_text().splitlines():
        if line.strip(): r = json.loads(line); rows[r['epoch']] = r  # resume có thể ghi trùng epoch: giữ bản cuối
rows = [rows[k] for k in sorted(rows)]
if not rows:
    print('Chưa có epoch nào hoàn thành.')
else:
    print(f"{'epoch':>5} {'MAE':>8} {'RMSE':>8} {'prec':>6} {'recall':>6} {'zeroFP':>6}")
    fmt = lambda v, n=3: '-' if v is None else f'{v:.{n}f}'
    for r in rows[-10:]:
        print(f"{r['epoch']:>5} {fmt(r['mae']):>8} {fmt(r['rmse']):>8} {fmt(r['precision']):>6} "
              f"{fmt(r['recall']):>6} {fmt(r.get('zero_count_fp_rate')):>6}")
    BLUE, ORANGE, INK, MUTED = '#257de0', '#f47230', '#191919', '#666666'
    ep = [r['epoch'] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    panels = [(axes[0], 'Sai số đếm (thấp hơn là tốt hơn)', [('mae', 'MAE'), ('rmse', 'RMSE')]),
              (axes[1], 'Point matching (cao hơn là tốt hơn)', [('precision', 'Precision'), ('recall', 'Recall')])]
    for ax, title, series in panels:
        for (key, label), color in zip(series, (BLUE, ORANGE)):
            ys = [r[key] if r[key] is not None else float('nan') for r in rows]
            ax.plot(ep, ys, color=color, lw=2, marker='o', ms=6, mec='white', mew=1.5, label=label)
            ax.annotate(label, (ep[-1], ys[-1]), xytext=(6, 0), textcoords='offset points', va='center', color=INK, fontsize=9)
        ax.set_title(title, loc='left', color=INK, fontsize=11)
        ax.set_xlabel('epoch', color=MUTED)
        ax.legend(frameon=False, loc='best')
        ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'): ax.spines[s].set_color('#cccccc')
        ax.tick_params(colors=MUTED)
    axes[1].set_ylim(0, 1.05)
    plt.tight_layout(); plt.show()
''')

EVAL = code(r'''
best_ck = RUN_DIR / 'best.pt'
if not best_ck.is_file():
    print('Chưa có best.pt (cần ít nhất một epoch hoàn thành).')
else:
    run(f'python -m mobilecount.train --config "{cfg_path}" --resume "{best_ck}" --eval-only')
    # Demo: exemplar là bbox đầu tiên của ảnh validation đầu tiên trong bộ đầu tiên
    from PIL import Image
    from IPython.display import display
    val_file = Path(VAL_FILES[0])
    rec = next(json.loads(l) for l in val_file.read_text().splitlines() if l.strip())
    obj = next(o for o in rec['objects'] if o.get('bbox'))
    gt_n = sum(o['category'] == obj['category'] for o in rec['objects'])
    box = ' '.join(repr(float(v)) for v in obj['bbox'])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    run(f'python -m mobilecount.infer --checkpoint "{best_ck}" --image "{val_file.parent / rec["image"]}" --box {box} '
        f'--output /content/demo/pred.jpg --device {dev}')
    print(f'Số đúng (ground truth) của loại "{obj.get("label", obj["category"])}": {gt_n}')
    display(Image.open('/content/demo/pred.jpg'))
''')

EXPORT = code(r'''
RUN_EXPORT = False  # đổi thành True khi muốn export
if RUN_EXPORT and best_ck.is_file():
    run(f'python -m mobilecount.export --checkpoint "{best_ck}" --out "{RUN_DIR}/exports" --split')
''')

TIPS = md(r'''
## Mẹo dùng Colab Pro
- **Chọn GPU** (`Runtime → Change runtime type`): L4 thường cân bằng giữa tốc độ và compute unit; T4 tốn ít nhất nhưng chậm hơn; A100 nhanh nhất nhưng tốn nhiều compute unit nhất và hay hết chỗ. Mức tiêu thụ hiện ở bảng Resources (góc trên bên phải).
- Colab Pro **không chạy nền**: giữ tab mở. Nếu bị ngắt kết nối thì Run all lại, notebook sẽ tự resume.
- Không đổi `BATCH_SIZE`, `EPOCHS`, `PRECISION` hay `DATASETS` giữa chừng một run. Muốn đổi thì đặt `RUN_NAME` mới.
- Khi xong việc: `Runtime → Disconnect and delete runtime` để ngừng tiêu thụ compute unit.
''')

train_nb = [md(r'''
# MobileCount — train trên Google Colab Pro

Notebook này **chạy lại được an toàn**: mỗi lần mở phiên mới chỉ cần `Runtime → Run all`. Nó tự lấy code, giải nén dữ liệu đã chuẩn bị từ Drive và **resume** từ checkpoint gần nhất.

**Thứ tự nên làm:**
| Bước | Runtime | Ô cấu hình | Thời gian |
|---|---|---|---|
| 1. Tải dữ liệu về Drive + chuẩn bị (một lần) | **CPU** — notebook riêng `colab_data.ipynb` | `DATASETS` | tuỳ số bộ đã chọn |
| 2. Smoke test | GPU bất kỳ | `DATASETS = ['synthetic']` | vài phút |
| 3. Train | GPU (khuyên dùng L4) | `DATASETS` giống bước 1 | nhiều phiên, tự resume |

Cần có trước: `MyDrive/AI/code/mobilecount-code.zip` (tạo bằng `python scripts/pack_colab.py` trên máy local). Mỗi khi code local thay đổi: chạy lại `pack_colab.py`, upload đè file zip, rồi Run all.
'''), settings(True),
    md('## 1. Kiểm tra môi trường + mount Google Drive'), ENV,
    md('## 2. Lấy code + cài thư viện'), CODE,
    DATA_MD, DATA_DEFS, DATA_LOOP, CONFIG_MD, CONFIG, TRAIN_MD, TRAIN,
    md('## 6. Metric validation theo epoch'), METRICS,
    md('## 7. Đánh giá `best.pt` trên validation + thử suy luận một ảnh'), EVAL,
    md('## 8. (Tuỳ chọn) Export ONNX vào `RUN_DIR/exports`'), EXPORT, TIPS]

data_nb = [md(r'''
# MobileCount — tải dữ liệu về Google Drive (runtime CPU)

Notebook này **không cần GPU**. Kiểm tra `Runtime → Change runtime type` đang để **CPU** để không tốn compute unit; ô dữ liệu sẽ tự dừng nếu phát hiện GPU.
Cần có trước: `MyDrive/AI/code/mobilecount-code.zip` (tạo bằng `python scripts/pack_colab.py` trên máy local). Sau đó chỉ cần `Runtime → Run all`.
Mặc định chuẩn bị cả sáu bộ trong `DATASETS`. Khi chạy lại, bộ nào đã có trên Drive sẽ được bỏ qua.

Nếu chọn cả sáu bộ, cần khoảng 120 GB trống trên Drive cho dữ liệu gốc và các file đã chuẩn bị. CLOC là bộ lớn nhất (~40 GB dữ liệu gốc).
''' + DATASET_TABLE), settings(False),
    md('## 1. Kiểm tra môi trường + mount Google Drive'), ENV,
    md('## 2. Lấy code + cài thư viện'), CODE,
    DATA_MD, DATA_DEFS, DATA_LOOP,
    md(r'''
## Xong
Khi phần tổng kết in `Sẵn sàng: [...]` với đủ các bộ bạn cần, dữ liệu đã nằm trên Drive. Tiếp theo:
1. `Runtime → Disconnect and delete runtime`
2. Mở `colab_train.ipynb`, chọn runtime GPU (L4), để `DATASETS` giống ở đây, rồi Run all. Notebook train sẽ giải nén các file tar có sẵn, không tải lại.
''')]

# The train notebook links to the dataset notes too.
train_nb[0]['source'] += ['\n', '\n', '**Các bộ dữ liệu:**\n'] + DATASET_TABLE.strip('\n').splitlines(True)

out = sys.argv[1]
meta = lambda gpu: dict(**(dict(accelerator='GPU') if gpu else {}), colab=dict(provenance=[], **(dict(gpuType='L4') if gpu else {})),
                        kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python'))
for name, cells, gpu in (('colab_train.ipynb', train_nb, True), ('colab_data.ipynb', data_nb, False)):
    path = os.path.join(out, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(dict(cells=cells, nbformat=4, nbformat_minor=0, metadata=meta(gpu)), f, ensure_ascii=False, indent=1); f.write('\n')
    print('wrote', path, len(cells), 'cells')
