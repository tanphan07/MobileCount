import argparse,json
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from .geometry import letterbox,crop_exemplar,tensor,decode
from .model import MobileCount

def load_model(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=False) # only trusted local files
    cfg=ck['config']; m=MobileCount(**{**cfg['model'],'pretrained':False}).to(device)
    m.load_state_dict(ck['model']); return m.eval(),cfg

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True)
    p.add_argument('--box',nargs=4,type=float,action='append',required=True,help='xyxy in original image; repeat for 1-3 exemplars')
    p.add_argument('--threshold',type=float); p.add_argument('--device',default='cpu'); p.add_argument('--output',default='prediction.jpg'); p.add_argument('--threads',type=int,default=0); a=p.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    model,cfg=load_model(a.checkpoint,a.device); d=cfg['data']; t=cfg['train']; im=Image.open(a.image).convert('RGB')
    if not 1<=len(a.box)<=3: raise ValueError('choose 1-3 exemplars of the same type')
    for x,y,z,w in a.box:
        if not (0<=x<z<=im.width and 0<=y<w<=im.height): raise ValueError('invalid exemplar bbox')
    x,meta=letterbox(im,d['image_size']); x=tensor(x).unsqueeze(0).to(a.device)
    es=torch.stack([tensor(crop_exemplar(im,b,d['exemplar_size'])) for b in a.box]).to(a.device)
    protos=tuple(v.mean(0,keepdim=True) for v in model.encode_exemplar(es))
    out=model.count(x,protos,include_density=False); threshold=t['threshold'] if a.threshold is None else a.threshold
    if not 0<threshold<1: raise ValueError('invalid threshold')
    points=decode(out,meta,threshold,t['peak_kernel']); result={'count':len(points),'points':[dict(x=float(x),y=float(y),confidence=float(s)) for x,y,s in points]}
    dr=ImageDraw.Draw(im)
    for x,y,z,w in a.box: dr.rectangle((x,y,z,w),outline='orange',width=3)
    for x,y,_ in points: dr.ellipse((x-3,y-3,x+3,y+3),fill='lime',outline='white')
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); im.save(path); path.with_suffix('.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result))
if __name__=='__main__': main()
