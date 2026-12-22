import json, random, math
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
from .geometry import tensor,letterbox,crop_exemplar,targets


def read_manifest(paths):
    records=[]; ids=set()
    for path in paths:
        path=Path(path)
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            r=json.loads(line); key=(r['source'],r['id'])
            if key in ids: raise ValueError(f'duplicate image: {key}')
            ids.add(key); r['image']=str(path.parent/r['image'])
            if not Path(r['image']).is_file(): raise FileNotFoundError(r['image'])
            for ob in r['objects']:
                x,y=ob['point']; w,h=r['width'],r['height']
                if not (math.isfinite(x) and math.isfinite(y) and 0<=x<w and 0<=y<h): raise ValueError(f'invalid point {key}')
                if ob.get('bbox') is not None:
                    a,b,c,d=ob['bbox']
                    if not (0<=a<c<=w and 0<=b<d<=h): raise ValueError(f'invalid bbox {key}')
            records.append(r)
    if not records: raise ValueError('empty manifest')
    return records


class CountingDataset(Dataset):
    def __init__(self, manifests, image_size=640, exemplar_size=96, train=True,
                 negative_prob=0., radius=1, tasks='image', seed=42, external_positive_prob=.25, eval_negatives=False):
        if image_size%32 or exemplar_size%32: raise ValueError('sizes must be divisible by 32')
        self.records=read_manifest(manifests); self.size=image_size; self.exsize=exemplar_size
        self.train=train; self.neg=negative_prob; self.radius=radius; self.seed=seed; self.epoch=0
        self.external_positive_prob=external_positive_prob; self.eval_negatives=eval_negatives
        self.groups=[]; self.bank=defaultdict(list); self.positive_bank=defaultdict(list); self.index=[]
        for i,r in enumerate(self.records):
            g=defaultdict(list)
            for ob in r['objects']: g[ob['category']].append(ob)
            self.groups.append(g)
            eligible=[k for k,v in g.items() if any(o.get('bbox') for o in v)]
            if r.get('exhaustive'):
                for k in eligible:
                    self.bank[r['source']].append((i,k))
                    self.positive_bank[(r['source'],k)].append(i)
            if eligible:
                if train and tasks=='image': self.index.append((i,None))
                else: self.index.extend((i,k) for k in sorted(eligible))
        # Explicit zero-count scenes and optional deterministic negative evaluation.
        for i,r in enumerate(self.records):
            if r.get('exhaustive') and (not self.groups[i] or (not train and eval_negatives)):
                if any(k not in self.groups[i] for _,k in self.bank[r['source']]): self.index.append((i,'__negative__'))
        if not self.index: raise ValueError('no samples with exemplars')

    def set_epoch(self,e): self.epoch=e
    def __len__(self): return len(self.index)
    def __getitem__(self,idx):
        # Worker-count independent augmentation and reproducible epoch resume.
        rng=random.Random(self.seed+idx*1000003+(self.epoch if self.train else 0)*1000000007)
        i,k=self.index[idx]; r=self.records[i]; g=self.groups[i]
        im=Image.open(r['image']).convert('RGB')
        if im.size!=(r['width'],r['height']): raise ValueError('image dimensions mismatch')
        if k is None: k=rng.choice([k for k,v in g.items() if any(o.get('bbox') for o in v)])
        source_i=i; source_k=k; negative=False
        forced=k=='__negative__'
        if forced or (self.train and r.get('exhaustive') and rng.random()<self.neg):
            # Only sample from same source with explicitly exhaustive, consistent category IDs.
            bank=self.bank[r['source']]
            for _ in range(30):
                if not bank: break
                j,c=rng.choice(bank)
                if c not in g and j!=i: source_i,source_k,negative=j,c,True; break
            if forced and not negative:
                source_i,source_k=next((j,c) for j,c in bank if c not in g); negative=True
        if not negative and self.train and r.get('exhaustive') and rng.random()<self.external_positive_prob:
            choices=self.positive_bank[(r['source'],k)]
            if choices: source_i=rng.choice(choices)
        sr=self.records[source_i]; sg=self.groups[source_i][source_k]
        box=rng.choice([o['bbox'] for o in sg if o.get('bbox')])
        sim=im if source_i==i else Image.open(sr['image']).convert('RGB')
        ex=crop_exemplar(sim,box,self.exsize)
        pts=[] if negative else [o['point'] for o in g[k]]
        if self.train:
            if rng.random()<.5:
                im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                pts=[(max(0,min(im.width-1e-4,im.width-x)),y) for x,y in pts]
            if rng.random()<.5: ex=ex.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            # Do not randomize hue: color/material may define the target.
            brightness=rng.uniform(.9,1.1); contrast=rng.uniform(.9,1.1)
            im=ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(brightness)).enhance(contrast)
            ex=ImageEnhance.Contrast(ImageEnhance.Brightness(ex).enhance(brightness)).enhance(contrast)
        im,meta=letterbox(im,self.size)
        gt,collisions=targets(pts,meta,self.size,radius=self.radius)
        return dict(image=tensor(im),exemplar=tensor(ex),gt=gt,points=pts,meta=meta,count=len(pts),collisions=collisions,category=source_k,id=r['id'])


def collate(samples):
    return dict(image=torch.stack([s['image'] for s in samples]),exemplar=torch.stack([s['exemplar'] for s in samples]),
                gt={k:torch.stack([s['gt'][k] for s in samples]) for k in samples[0]['gt']},
                **{k:[s[k] for s in samples] for k in ('points','meta','count','collisions','category','id')})
