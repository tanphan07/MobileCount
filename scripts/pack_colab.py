"""Zip the repository for Colab: python scripts/pack_colab.py -> dist/mobilecount-code.zip.

Upload the zip to Google Drive at MyDrive/AI/code/mobilecount-code.zip (path used by
notebooks/colab_train.ipynb). Data, checkpoints and exports are excluded.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'data', 'runs', 'exports', 'dist', 'demo', 'demo_app', '.venv', '.git', '__pycache__', '.pytest_cache', '.ipynb_checkpoints'}
SKIP_SUFFIXES = {'.pt', '.onnx', '.tar', '.zip', '.pyc'}


def main():
    out = ROOT / 'dist' / 'mobilecount-code.zip'
    out.parent.mkdir(exist_ok=True)
    files = []
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if path.is_dir() or any(p in SKIP_DIRS or p.endswith('.egg-info') for p in rel.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        files.append((path, rel))
    tmp = out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for path, rel in files:
            # Fixed top-level folder, whatever the local checkout is called.
            z.write(path, Path('mobilecount') / rel)
    tmp.replace(out)
    print(f'{out}: {len(files)} files, {out.stat().st_size / 1024:.0f} KiB')
    print('Upload to Google Drive: MyDrive/AI/code/mobilecount-code.zip')


if __name__ == '__main__':
    main()
