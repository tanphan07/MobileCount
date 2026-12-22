import argparse, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch, yaml
from torch.utils.data import DataLoader
from .model import MobileCount
from .data import CountingDataset,collate
from .losses import counting_loss
from .geometry import decode
from .metrics import Metrics


def hms(sec):
    m,s=divmod(int(sec),60); h,m=divmod(m,60); d,h=divmod(h,24)
    return f'{d}d{h:02d}:{m:02d}:{s:02d}' if d else f'{h}:{m:02d}:{s:02d}'

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def atomic_save(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp')
    torch.save(obj,temp); os.replace(temp,path)

def dataset(cfg,train):
    d=cfg['data']; return CountingDataset(d['train' if train else 'val'],d['image_size'],d['exemplar_size'],train,d.get('negative_prob',0),d.get('radius',1),d.get('tasks','image'),cfg['seed'],d.get('external_positive_prob',.25),d.get('eval_negatives',False))

def loader(ds,cfg,epoch=0,train=False,start_batch=0):
    t=cfg['train']; generator=torch.Generator().manual_seed(cfg['seed']+epoch)
    indices=torch.randperm(len(ds),generator=generator).tolist() if train else list(range(len(ds)))
    batches=[indices[i:i+t['batch_size']] for i in range(0,len(indices),t['batch_size'])]
    # Avoid singleton batches only if training BN on spatial 1x1 (normally not needed).
    return DataLoader(ds,batch_sampler=batches[start_batch:],num_workers=t['workers'],pin_memory=torch.cuda.is_available(),collate_fn=collate,generator=generator)

@torch.inference_mode()
def evaluate(model,ds,cfg,device):
    model.eval(); metric=Metrics(); t=cfg['train']
    for b in loader(ds,cfg):
        out=model(b['image'].to(device),b['exemplar'].to(device))
        for i,meta in enumerate(b['meta']):
            pred=decode({k:v[i:i+1] for k,v in out.items()},meta,t['threshold'],t['peak_kernel'])
            # Radius defined in network input pixels; map predictions and GT into that space.
            scale=np.array(meta[:2]); pp=pred.copy(); pp[:,:2]*=scale; gg=np.asarray(b['points'][i],dtype=float).reshape(-1,2)*scale
            metric.add(pp,gg,t['match_radius'],b['collisions'][i])
    return metric.result()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/base.yaml')
    checkpoint_options = p.add_mutually_exclusive_group()
    checkpoint_options.add_argument('--resume')
    checkpoint_options.add_argument('--init-weights', help='initialize from a model checkpoint and start a new run')
    p.add_argument('--output')
    p.add_argument('--device', default='auto')
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--max-steps', type=int, help='stop after this global step, saving a resumable checkpoint')
    p.add_argument('--threads', type=int, default=0)
    a = p.parse_args()
    if a.eval_only and not a.resume:
        p.error('--eval-only requires --resume')
    if a.threads: torch.set_num_threads(a.threads)
    cfg=yaml.safe_load(Path(a.config).read_text()); t=cfg['train']; seed_all(cfg['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
    source = a.resume or a.init_weights
    # Checkpoints contain optimizer and RNG state. Load only trusted checkpoints.
    checkpoint = torch.load(source, map_location='cpu', weights_only=False) if source else None
    mc=cfg['model'].copy()
    if checkpoint is not None: mc['pretrained']=False
    model=MobileCount(**mc).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
    ck = checkpoint if a.resume else None
    del checkpoint
    print(f'device={device}, parameters={sum(p.numel() for p in model.parameters()):,}',flush=True)
    val=dataset(cfg,False)
    if a.eval_only:
        print(json.dumps(evaluate(model,val,cfg,device),indent=2)); return
    ds=dataset(cfg,True); out=Path(a.output or t['output']); out.mkdir(parents=True,exist_ok=True)
    # Runtime-only speedups (not part of the resume check): NHWC layout and a compiled training forward.
    # Checkpoints always come from the uncompiled `model`, so their keys never carry the _orig_mod. prefix.
    cl=device.type=='cuda' and t.get('channels_last',False); fmt=torch.channels_last if cl else torch.preserve_format
    if cl: model=model.to(memory_format=torch.channels_last)
    fwd=torch.compile(model,dynamic=False) if t.get('compile',False) else model
    head=[p for k,p in model.named_parameters() if not k.startswith('backbone.')]
    opt=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':t['lr_backbone']},{'params':head,'lr':t['lr_head']}],weight_decay=t['weight_decay'])
    steps=math.ceil(len(ds)/t['batch_size']); total=t['epochs']*steps; warm=t['warmup_epochs']*steps
    def factor(s):
        if s<warm: return max(.01,(s+1)/max(1,warm))
        return .05+.95*(1+math.cos(math.pi*min(1,(s-warm)/max(1,total-warm))))/2
    sched=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    precision=t['precision']; amp=device.type=='cuda' and precision in ('bf16','fp16')
    # is_bf16_supported() is True on T4 via emulation in recent PyTorch; require native BF16 (Ampere+).
    if amp and precision=='bf16' and torch.cuda.get_device_capability(device)[0]<8: raise ValueError('GPU has no native BF16 (e.g. T4); use fp16')
    dtype=torch.bfloat16 if precision=='bf16' else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=amp and precision=='fp16')
    start=skip=step=0; best=float('inf')
    if ck:
        # Strict config match for optimizer/schedule and sample order; output/device may change.
        old=ck['config']; keys=('seed','model','data')
        if any(old[k]!=cfg[k] for k in keys) or any(old['train'][k]!=t[k] for k in ('epochs','batch_size','lr_backbone','lr_head','weight_decay','warmup_epochs','precision','freeze_bn','clip_grad')):
            raise ValueError('resume config differs; use a separate fine-tune run')
        if ck['steps_per_epoch']!=steps: raise ValueError('dataset size changed')
        opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
        start,skip,step,best=ck['epoch'],ck['next_batch'],ck['step'],ck['best']
        random.setstate(ck['rng']['python']); np.random.set_state(ck['rng']['numpy']); torch.set_rng_state(ck['rng']['torch'])
        if device.type=='cuda' and ck['rng']['cuda'] is not None: torch.cuda.set_rng_state_all(ck['rng']['cuda'])
    def save(epoch,batch,name='last.pt'):
        atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,next_batch=batch,step=step,best=best,config=cfg,steps_per_epoch=steps,rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)),out/name)
    for epoch in range(start,t['epochs']):
        ds.set_epoch(epoch); model.train()
        if t.get('freeze_bn'): model.freeze_bn()
        first=skip if epoch==start else 0; now=time.monotonic(); seen=0
        for j,b in enumerate(loader(ds,cfg,epoch,True,first),first):
            x=b['image'].to(device,non_blocking=True,memory_format=fmt); e=b['exemplar'].to(device,non_blocking=True,memory_format=fmt); gt={k:v.to(device,non_blocking=True) for k,v in b['gt'].items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=dtype,enabled=amp):
                pred=fwd(x,e)
                loss,_=counting_loss(
                    pred,gt,
                    density_weight=t.get('density_weight',1.),
                    count_weight=t.get('count_weight',.1),
                    empty_divisor=t.get('empty_divisor',256.),
                )
            if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite loss at step {step}')
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),t['clip_grad'])
            prev_scale=scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale()>=prev_scale: sched.step()
            step+=1; seen+=len(x)
            if step%20==0 or j==first:
                sps=seen/max(.001,time.monotonic()-now); left=(steps-j-1)*t['batch_size']/sps  # ETA excludes validation time
                print(f'epoch={epoch+1}/{t["epochs"]} step={step} batch={j+1}/{steps} loss={loss.item():.4f} samples/s={sps:.1f} '
                      f'eta_epoch={hms(left)} eta_total={hms(left+(t["epochs"]-epoch-1)*steps*t["batch_size"]/sps)}',flush=True)
            if t['checkpoint_steps'] and step%t['checkpoint_steps']==0: save(epoch,j+1)
            if a.max_steps and step>=a.max_steps: save(epoch,j+1); print('Stopped at requested global step; resume from last.pt.'); return
        result=evaluate(model,val,cfg,device); result['epoch']=epoch+1; print(json.dumps(result),flush=True)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
        improved=result['mae']<best
        if improved: best=result['mae']; save(epoch+1,0,'best.pt')
        save(epoch+1,0)
if __name__=='__main__': main()
