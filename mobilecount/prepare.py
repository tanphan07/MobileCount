"""Normalize sources to local RGB JPEGs + JSONL, preserving official splits."""
import argparse, json, hashlib, random, os, io, re, zipfile
from pathlib import Path
from PIL import Image, ImageDraw
from collections import Counter, defaultdict

Image.MAX_IMAGE_PIXELS = None  # remote-sensing sources exceed PIL's bomb limit; inputs are trusted datasets


def write_split(root,split,rows):
    """rows yields (image, record). image is a PIL image, or JPEG bytes copied without re-encoding."""
    root=Path(root); dest=root/'images'/split; dest.mkdir(parents=True,exist_ok=True)
    path=root/f'{split}.jsonl'; tmp=path.with_suffix('.tmp'); n=0
    with tmp.open('w') as f:
        for im,r in rows:
            key=hashlib.sha256(f"{r['source']}:{r['id']}".encode()).hexdigest()[:24]
            p=dest/f'{key}.jpg'
            if isinstance(im,bytes):
                pil=Image.open(io.BytesIO(im))
                if pil.format=='JPEG' and pil.mode in ('RGB','L'): p.write_bytes(im); size=pil.size
                else: pil=pil.convert('RGB'); pil.save(p,quality=95,subsampling=0); size=pil.size
            else:
                im.convert('RGB').save(p,quality=95,subsampling=0); size=im.size
            r.update(image=str(p.relative_to(root)),width=size[0],height=size[1])
            f.write(json.dumps(r,ensure_ascii=False)+'\n'); n+=1
    if not n: tmp.unlink(); raise ValueError(f'no rows: {split}')
    os.replace(tmp,path); print(f'{path}: {n} images',flush=True)


def clip_box(box,w,h,xywh=False):
    x1,y1,a,b=map(float,box); x2,y2=(x1+a,y1+b) if xywh else (a,b)
    x1,y1,x2,y2=max(0.,x1),max(0.,y1),min(float(w),x2),min(float(h),y2)
    return [x1,y1,x2,y2] if x1<x2 and y1<y2 else None


def clamp_point(p,w,h):
    return [min(max(float(p[0]),0.),w-1e-3),min(max(float(p[1]),0.),h-1e-3)]


def attach_boxes(points,boxes,w,h,category,label=None):
    """Points of one category plus exemplar boxes (XYXY). Each box is attached to a distinct annotated
    point inside it, so no extra instance is counted. Returns (objects, unmatched box count)."""
    objects=[dict(category=category,point=clamp_point(p,w,h)) for p in points]
    if label: [o.update(label=label) for o in objects]
    used=set(); unmatched=0
    for box in boxes:
        b=clip_box(box,w,h)
        cand=[j for j,o in enumerate(objects) if b and j not in used and b[0]<=o['point'][0]<=b[2] and b[1]<=o['point'][1]<=b[3]]
        if not cand: unmatched+=1; continue
        j=min(cand,key=lambda j:(objects[j]['point'][0]-(b[0]+b[2])/2)**2+(objects[j]['point'][1]-(b[1]+b[3])/2)**2)
        used.add(j); objects[j]['bbox']=b
    return objects,unmatched


def mixcount_row(row):
    im=row['image'].convert('RGB'); obs=row['objects']; names=row['class_names']
    boxes=obs['bbox']; cats=obs['category']; gids=obs.get('global_category_id')
    if len(boxes)!=len(cats) or (gids is not None and len(gids)!=len(boxes)): raise ValueError('inconsistent object arrays')
    objects=[]; exhaustive=True
    for i,(box,c) in enumerate(zip(boxes,cats)):
        x,y,w,h=map(float,box); c=int(c)
        if not 0<=c<len(names): raise ValueError('invalid local category')
        a,b=max(0.,x),max(0.,y); d,e=min(float(im.width),x+w),min(float(im.height),y+h)
        if not (a<d and b<e): raise ValueError('degenerate bbox')
        gid=gids[i] if gids is not None else None
        if gid is None or int(gid)<0: exhaustive=False
        category=f'global:{int(gid)}' if gid is not None and int(gid)>=0 else f'name:{names[c]}'
        objects.append(dict(category=category,label=names[c],bbox=[a,b,d,e],point=[(a+d)/2,(b+e)/2]))
    # A mismatch is a data issue, not permission to silently drop targets.
    if len(objects)!=int(row['total_count']) or Counter(map(int,cats))!=Counter({i:int(n) for i,n in enumerate(row['class_counts']) if n}):
        raise ValueError(f'count mismatch {row["file_name"]}')
    return im,dict(id=row['file_name'],source='mixcount',exhaustive=exhaustive,objects=objects)


def mixcount(args):
    from datasets import load_dataset, Image as HFImage
    for split in args.splits:
        if args.parquet:
            prefix={'train':'train','validation':'val','test':'test'}[split]
            files=sorted(str(p) for p in Path(args.parquet).rglob(f'{prefix}-*.parquet'))
            if not files: raise FileNotFoundError(f'no {prefix} parquet files')
            ds=load_dataset('parquet',data_files=files,split='train',streaming=True)
        else:
            ds=load_dataset('CorentinDumery/MixCount',split=split,streaming=True,revision=args.revision)
        if args.limit: ds=ds.take(args.limit)
        write_split(args.out,split,(mixcount_row(r) for r in ds))


def synthetic(args):
    # Different textures/colors, similar shape. Held-out material/color classes in val/test.
    palette={'wood':(168,112,64),'steel':(140,151,160),'plastic':(65,121,187),'rubber':(68,75,68),
             'copper':(190,98,55),'ivory':(218,210,175),'jade':(73,144,110),'slate':(97,107,130)}
    for si,split in enumerate(args.splits):
        rng=random.Random(args.seed+si*100000)
        labels=list(palette)[:4] if split=='train' else list(palette)[4:6] if split=='validation' else list(palette)[6:]
        def rows():
            for i in range(args.limit or 100):
                im=Image.new('RGB',(256,224),tuple(rng.randint(210,240) for _ in range(3))); dr=ImageDraw.Draw(im); objects=[]
                cells=rng.sample([(x,y) for y in range(5) for x in range(6)],rng.randint(5,25))
                for j,(x,y) in enumerate(cells):
                    k=rng.choice(labels); c=palette[k]; x=x*40+7+rng.randint(0,5); y=y*42+6+rng.randint(0,5); w=rng.randint(16,25); h=rng.randint(16,27)
                    dr.rectangle((x,y,x+w-1,y+h-1),fill=c,outline=tuple(max(0,v-28) for v in c),width=1)
                    if k in ('wood','copper'):
                        for t in range(3,h-2,5): dr.line((x+2,y+t,x+w-3,y+t),fill=tuple(max(0,v-20) for v in c))
                    if k in ('steel','slate'): dr.line((x+2,y+2,x+w-3,y+2),fill=(215,218,221),width=2)
                    objects.append(dict(category=k,bbox=[x,y,x+w,y+h],point=[x+w/2,y+h/2]))
                yield im,dict(id=f'{split}-{i}',source='synthetic',exhaustive=True,objects=objects)
        write_split(args.out,split,rows())


def fsc(args):
    # Official annotations: box_examples_coordinates are quadrilaterals in images_384_VarV2 coordinates.
    ann=json.loads(Path(args.annotations).read_text()); splits=json.loads(Path(args.split_file).read_text())
    classes={}
    for line in Path(args.classes).read_text().splitlines():
        if line.strip():
            name,cls=line.split(maxsplit=1); classes[name]=cls.strip()
    for split in args.splits:
        key='val' if split=='validation' else split; stats=Counter()
        def rows():
            for name in splits[key][:args.limit or None]:
                r=ann[name]; im=Image.open(Path(args.images)/name).convert('RGB'); category=classes[name]
                boxes=[]
                for quad in r['box_examples_coordinates']:
                    xs,ys=zip(*quad); boxes.append([min(xs),min(ys),max(xs),max(ys)])
                objects,bad=attach_boxes(r['points'],boxes,im.width,im.height,category)
                # About 2% of images have an exemplar box with no annotated point inside: drop that box only.
                stats['unmatched_exemplars']+=bad
                if not any('bbox' in o for o in objects): stats['skipped_images']+=1; continue
                yield im,dict(id=name,source='fsc147',exhaustive=False,objects=objects)
        write_split(args.out,split,rows()); print(f'  {split}: {dict(stats)}',flush=True)


def cocount_split(category,val_percent):
    # Hold out whole category pairs: frames of one video are near-duplicates.
    return 'validation' if int(hashlib.sha256(category.encode()).hexdigest()[:8],16)%100<val_percent else 'train'


def cocount_row(row,tolerance=.05):
    """One CoCount-train row (positive and negative category in one image) -> (record, reason or None)."""
    w=h=None
    if row.get('width'): w,h=row['width'],row['height']
    objects=[]
    for side,key in (('pos','positive'),('neg','negative')):
        pts=row[f'{side}_points'] or []; count=int(row[f'{side}_count'])
        # Some frames have unlabeled instances: the point list must match the stated count closely.
        if abs(count-len(pts))>max(1,tolerance*count): return None,'count_mismatch'
        label=re.sub(r'\.$','',row[f'{side}_caption'].strip()).strip()
        obs,_=attach_boxes(pts,row[f'{key}_exemplars'] or [],w,h,f'cocount:{label.lower()}',label)
        objects+=obs
    if not any('bbox' in o for o in objects): return None,'no_exemplar'
    if len({o['category'] for o in objects})<2: return None,'same_caption'
    return dict(id=row['image_name'],source='cocount',exhaustive=False,group=row['category'],video=row['video_id'],objects=objects),None


def cocount(args):
    """CoCount (BBVisual/CoCount-train). Only the train release has point labels, so validation is a held-out
    set of category pairs from it (--val-percent)."""
    from datasets import load_dataset, Image as HFImage
    files=sorted(str(p) for p in Path(args.parquet).rglob('*.parquet'))
    if not files: raise FileNotFoundError(f'no parquet files in {args.parquet}')
    for split in args.splits:
        if split=='test': print('CoCount: the released test set has no point labels; skipped',flush=True); continue
        ds=load_dataset('parquet',data_files=files,split='train',streaming=True).cast_column('image',HFImage(decode=False))
        stats=Counter()
        def rows():
            seen=set(); n=0
            for r in ds:
                if r['image_name'] in seen or cocount_split(r['category'],args.val_percent)!=split: continue
                seen.add(r['image_name'])  # each frame appears twice with positive/negative swapped
                data=r['image']['bytes']; r['width'],r['height']=Image.open(io.BytesIO(data)).size
                rec,why=cocount_row(r,args.tolerance)
                if why: stats[why]+=1; continue
                yield data,rec; n+=1
                if args.limit and n>=args.limit: return
        write_split(args.out,split,rows()); print(f'  {split}: skipped {dict(stats)}',flush=True)


def fscd_lvis(args):
    """FSCD-LVIS zip from the Counting-DETR authors (research use only, no redistribution)."""
    z=zipfile.ZipFile(args.zip); root='FSCD_LVIS/'
    for split in args.splits:
        key={'train':'train','validation':'val','test':'test'}[split]
        if args.unseen:
            if key=='val': print('FSCD-LVIS unseen split has no validation set; skipped',flush=True); continue
            count_name,inst_name=f'unseen_count_{key}.json',f'unseen_instances_{key}.json'
        else: count_name,inst_name=f'count_{key}.json',f'instances_{key}.json'
        c=json.loads(z.read(root+'annotations/'+count_name)); inst=json.loads(z.read(root+'annotations/'+inst_name))
        # Count files carry exemplars and points; instance files carry the LVIS category of each image.
        files={im['id']:im['file_name'] for im in inst['images']}; cats=defaultdict(Counter)
        for a in inst['annotations']: cats[files[a['image_id']]][a['category_id']]+=1
        images={im['id']:im for im in c['images']}; stats=Counter()
        def rows():
            n=0
            for a in c['annotations']:
                im=images[a['image_id']]; name=im['file_name']
                if not cats[name]: stats['no_category']+=1; continue
                cid=cats[name].most_common(1)[0][0]; w,h=im['width'],im['height']
                boxes=[clip_box(b,w,h,xywh=True) for b in a['boxes']]
                objects,bad=attach_boxes(a['points'],[b for b in boxes if b],w,h,f'lvis:{cid}')
                stats['unmatched_exemplars']+=bad
                if not any('bbox' in o for o in objects): stats['skipped_images']+=1; continue
                data=z.read(root+'images/'+name)
                if Image.open(io.BytesIO(data)).size!=(w,h): stats['size_mismatch']+=1; continue
                yield data,dict(id=name,source='fscd_lvis',exhaustive=False,key=f'coco:{int(Path(name).stem)}',objects=objects); n+=1
                if args.limit and n>=args.limit: return
        write_split(args.out,split,rows()); print(f'  {split}: {dict(stats)}',flush=True)


def open_json(path,member=None):
    """Binary stream for a .json, a .json.zip (first member) or a member of a zip."""
    path=Path(path)
    if path.suffix=='.zip':
        z=zipfile.ZipFile(path); return z.open(member or next(n for n in z.namelist() if n.endswith('.json')))
    return path.open('rb')


def lvis_groups(images,annotations,min_count=3):
    """Federated LVIS -> per image, exhaustively labeled categories only. An image is kept when one of its
    exhaustive categories has at least min_count instances (a counting task, not a single object)."""
    groups=defaultdict(lambda: defaultdict(list))
    for a in annotations:
        im=images.get(a['image_id'])
        if im is None or a['category_id'] in im['not_exhaustive']: continue
        b=clip_box(a['bbox'],im['width'],im['height'],xywh=True)
        if b: groups[a['image_id']][a['category_id']].append(b)
    return {i:g for i,g in groups.items() if max(map(len,g.values()))>=min_count}


def lvis(args):
    """LVIS v1 annotations (CC BY 4.0) on COCO 2017 images, read straight from the COCO zips."""
    import ijson
    zips=[zipfile.ZipFile(p) for p in args.images]; members={}
    for z in zips:
        for n in z.namelist():
            if n.endswith('.jpg'): members['/'.join(n.split('/')[-2:])]=(z,n)  # e.g. train2017/000000391895.jpg
    for split in args.splits:
        if split=='test': print('LVIS test annotations are not public; skipped',flush=True); continue
        ann=Path(args.annotations)/f'lvis_v1_{"train" if split=="train" else "val"}.json'
        if not ann.exists(): ann=ann.with_suffix('.json.zip')
        names={c['id']:c['name'] for c in ijson.items(open_json(ann),'categories.item')}
        images={}
        for im in ijson.items(open_json(ann),'images.item'):
            images[im['id']]=dict(width=im['width'],height=im['height'],not_exhaustive=set(im['not_exhaustive_category_ids']),
                                  member='/'.join(im['coco_url'].split('/')[-2:]))
        groups=lvis_groups(images,ijson.items(open_json(ann),'annotations.item',use_float=True),args.min_count)
        ids=sorted(groups)
        if split=='validation' and args.max_val:
            ids=sorted(ids,key=lambda i:hashlib.sha256(str(i).encode()).hexdigest())[:args.max_val]
        if args.limit: ids=ids[:args.limit]
        stats=Counter()
        def rows():
            for i in ids:
                im=images[i]
                if im['member'] not in members: stats['missing_image']+=1; continue
                z,name=members[im['member']]; data=z.read(name)
                objects=[dict(category=f'lvis:{cid}',label=names[cid],bbox=b,point=[(b[0]+b[2])/2,(b[1]+b[3])/2])
                         for cid,boxes in sorted(groups[i].items()) for b in boxes]
                yield data,dict(id=str(i),source='lvis',exhaustive=False,key=f'coco:{i}',objects=objects)
        write_split(args.out,split,rows()); print(f'  {split}: {len(ids)} images kept of {len(images)}; {dict(stats)}',flush=True)


def fit_image(im,objects,max_side):
    """Downscale very large images (remote sensing) and their annotations to max_side."""
    s=max_side/max(im.size)
    if not max_side or s>=1: return im,objects
    im=im.resize((max(1,round(im.width*s)),max(1,round(im.height*s))),Image.Resampling.LANCZOS)
    for o in objects:
        o['point']=clamp_point([v*s for v in o['point']],im.width,im.height)
        if 'bbox' in o:
            b=clip_box([v*s for v in o['bbox']],im.width,im.height)
            if b: o['bbox']=b
            else: del o['bbox']
    return im,objects


CLOC_EXCLUDE=('FSC147','FSCD_LVIS')  # also prepared from their own releases: avoid duplicate/leaked images


def cloc_record(r,w,h):
    """CLOC record -> objects. Uses selected_annotation (classes the authors kept for counting)."""
    objects=[]
    for name,a in (r.get('selected_annotation') or r['annotation']).items():
        pts=a.get('point') or []; boxes=a.get('bbox') or []
        if len(pts)==len(boxes) and boxes:
            for p,b in zip(pts,boxes):
                o=dict(category=f'cloc:{name.lower()}',label=name,point=clamp_point(p,w,h)); b=clip_box(b,w,h)
                if b: o['bbox']=b
                objects.append(o)
        else:
            objects+=attach_boxes(pts,boxes,w,h,f'cloc:{name.lower()}',name)[0]
    return objects


def cloc(args):
    """CLOC: only records whose image is in the redistributable augmented archive."""
    import ijson
    za=zipfile.ZipFile(args.images); available=set(za.namelist()); zn=zipfile.ZipFile(args.annotations)
    for split in args.splits:
        key={'train':'train','validation':'val','test':'test'}[split]; stats=Counter()
        member=next(n for n in zn.namelist() if n.endswith(f'/{key}_split.json'))
        def rows():
            n=0
            for idx,r in ijson.kvitems(zn.open(member),'',use_float=True):
                p=r['image_path']
                if not p.startswith('augmented/') or p not in available: stats['not_redistributed']+=1; continue
                if any(x in r['image_from'] or x in p for x in CLOC_EXCLUDE): stats['excluded_source']+=1; continue
                im=Image.open(io.BytesIO(za.read(p))).convert('RGB')
                objects=cloc_record(r,im.width,im.height)
                im,objects=fit_image(im,objects,args.max_side)
                if not any('bbox' in o for o in objects): stats['no_exemplar']+=1; continue
                yield im,dict(id=str(idx),source='cloc',exhaustive=False,origin=r['image_from'],objects=objects); n+=1
                if args.limit and n>=args.limit: return
        write_split(args.out,split,rows()); print(f'  {split}: {dict(stats)}',flush=True)


def dedup(args):
    """Drop training records whose cross-dataset key (e.g. coco:<id>) occurs in any holdout manifest.
    Writes <name>.dedup.jsonl beside each training manifest; image paths stay valid."""
    held=set()
    for p in args.holdout:
        for line in Path(p).read_text().splitlines():
            if line.strip() and (k:=json.loads(line).get('key')): held.add(k)
    for p in args.inputs:
        p=Path(p); out=p.with_name(p.stem+'.dedup.jsonl'); kept=dropped=0
        with out.with_suffix('.tmp').open('w') as f:
            for line in p.read_text().splitlines():
                if not line.strip(): continue
                if json.loads(line).get('key') in held: dropped+=1; continue
                f.write(line+'\n'); kept+=1
        os.replace(out.with_suffix('.tmp'),out); print(f'{out}: kept {kept}, dropped {dropped} overlapping holdout images',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=['mixcount','synthetic','fsc147','cocount','fscd_lvis','lvis','cloc','dedup']); p.add_argument('--out')
    p.add_argument('--splits',nargs='+',choices=['train','validation','test'],default=['train','validation']); p.add_argument('--limit',type=int,help='at most N images per split (quick tests)'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--parquet'); p.add_argument('--revision',default='main'); p.add_argument('--annotations'); p.add_argument('--split-file'); p.add_argument('--classes')
    p.add_argument('--images',nargs='+',help='FSC: image folder; LVIS: COCO zips; CLOC: augmented zip')
    p.add_argument('--zip',help='FSCD_LVIS.zip'); p.add_argument('--unseen',action='store_true',help='FSCD-LVIS unseen-class split')
    p.add_argument('--val-percent',type=int,default=10,help='CoCount: category pairs held out for validation')
    p.add_argument('--tolerance',type=float,default=.05,help='CoCount: max relative gap between stated count and points')
    p.add_argument('--min-count',type=int,default=3,help='LVIS: keep images with a category of at least N instances')
    p.add_argument('--max-val',type=int,help='LVIS: deterministic validation subset size')
    p.add_argument('--max-side',type=int,default=2048,help='CLOC: downscale larger images')
    p.add_argument('--holdout',nargs='+'); p.add_argument('--inputs',nargs='+')
    a=p.parse_args()
    if a.source=='fsc147' and a.images: a.images=a.images[0]
    if a.source=='cloc' and a.images: a.images=a.images[0]
    if a.source!='dedup' and not a.out: p.error('--out is required')
    {'mixcount':mixcount,'synthetic':synthetic,'fsc147':fsc,'cocount':cocount,'fscd_lvis':fscd_lvis,'lvis':lvis,'cloc':cloc,'dedup':dedup}[a.source](a)
if __name__=='__main__': main()
