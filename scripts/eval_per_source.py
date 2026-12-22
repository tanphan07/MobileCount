"""Single-pass per-source validation and threshold sweep for MobileCount checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mobilecount.data import CountingDataset, collate
from mobilecount.geometry import decode
from mobilecount.infer import load_model
from mobilecount.metrics import Metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--sources', nargs='+', default=['mixcount', 'fsc147', 'cocount', 'fscd_lvis', 'lvis', 'cloc'])
    p.add_argument('--thresholds', nargs='+', type=float, default=[0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = load_model(args.checkpoint, device=device)
    if device.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
    d, t = cfg['data'], cfg['train']
    thresholds = sorted(args.thresholds)
    min_th = thresholds[0]

    overall = {th: Metrics() for th in thresholds}
    overall_pos = {th: Metrics() for th in thresholds}
    per_source = {s: {th: Metrics() for th in thresholds} for s in args.sources}
    per_source_pos = {s: {th: Metrics() for th in thresholds} for s in args.sources}

    use_bf16 = device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for s in args.sources:
            val_path = Path(args.data_root) / s / 'validation.jsonl'
            ds = CountingDataset(
                [val_path], d['image_size'], d['exemplar_size'], False,
                0.0, d.get('radius', 1), d.get('tasks', 'image'), cfg['seed'],
                0.0, d.get('eval_negatives', True),
            )
            dl = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=4, pin_memory=(device.type == 'cuda'), collate_fn=collate,
            )
            for b in dl:
                fmt = torch.channels_last if device.type == 'cuda' else torch.preserve_format
                x = b['image'].to(device, non_blocking=True, memory_format=fmt)
                e = b['exemplar'].to(device, non_blocking=True, memory_format=fmt)
                out = model(x, e)
                hm, off = out['heatmap'].float(), out['offset'].float()
                for i, meta in enumerate(b['meta']):
                    pred_all = decode({'heatmap': hm[i:i + 1], 'offset': off[i:i + 1]}, meta, min_th, t['peak_kernel'])
                    scale = np.array(meta[:2])
                    pred_all[:, :2] *= scale
                    gg = np.asarray(b['points'][i], dtype=float).reshape(-1, 2) * scale
                    coll = b['collisions'][i]
                    is_pos = len(gg) > 0
                    for th in thresholds:
                        pp = pred_all[pred_all[:, 2] >= th] if len(pred_all) else pred_all
                        overall[th].add(pp, gg, t['match_radius'], coll)
                        per_source[s][th].add(pp, gg, t['match_radius'], coll)
                        if is_pos:
                            overall_pos[th].add(pp, gg, t['match_radius'], coll)
                            per_source_pos[s][th].add(pp, gg, t['match_radius'], coll)
            print(f'Done source={s} ({len(ds)} tasks)', flush=True)

    report = {
        'checkpoint': str(args.checkpoint),
        'device': str(device),
        'overall': {f'{th:.2f}': overall[th].result() for th in thresholds},
        'overall_positive_only': {f'{th:.2f}': overall_pos[th].result() for th in thresholds},
        'per_source': {s: {f'{th:.2f}': per_source[s][th].result() for th in thresholds} for s in args.sources},
        'per_source_positive_only': {s: {f'{th:.2f}': per_source_pos[s][th].result() for th in thresholds} for s in args.sources},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f'Saved report to {out_path}', flush=True)
    for th in thresholds:
        k = f'{th:.2f}'
        r, rp = report['overall'][k], report['overall_positive_only'][k]
        zfp = '-' if r['zero_count_fp_rate'] is None else f"{r['zero_count_fp_rate'] * 100:.1f}%"
        print(f"ALL th={k}: MAE={r['mae']:.2f} (pos={rp['mae']:.2f}) RMSE={r['rmse']:.2f} P={r['precision'] * 100:.1f}% R={r['recall'] * 100:.1f}% ZFP={zfp}", flush=True)


if __name__ == '__main__':
    main()
