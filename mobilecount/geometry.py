import math
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

MEAN=np.array([.485,.456,.406],dtype=np.float32)
STD=np.array([.229,.224,.225],dtype=np.float32)

def tensor(im):
    x=np.asarray(im,dtype=np.float32)/255.
    return torch.from_numpy(((x-MEAN)/STD).transpose(2,0,1).copy())


def letterbox(im,size):
    w,h=im.size
    s=min(size/w,size/h); nw,nh=max(1,round(w*s)),max(1,round(h*s))
    l,t=(size-nw)//2,(size-nh)//2
    out=Image.new('RGB',(size,size),(124,116,104))
    out.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(l,t))
    return out,(nw/w,nh/h,l,t,nw,nh)


def crop_exemplar(im,box,size,context=.05):
    x1,y1,x2,y2=box; w,h=x2-x1,y2-y1
    b=(max(0,math.floor(x1-w*context)),max(0,math.floor(y1-h*context)),
       min(im.width,math.ceil(x2+w*context)),min(im.height,math.ceil(y2+h*context)))
    if b[2]<=b[0] or b[3]<=b[1]: raise ValueError('empty exemplar')
    return letterbox(im.crop(b),size)[0]


def targets(points,meta,size,stride=4,radius=1):
    n=size//stride
    sx,sy,l,t,nw,nh=meta
    hm=np.zeros((1,n,n),np.float32); off=np.zeros((2,n,n),np.float32)
    mask=np.zeros((1,n,n),np.float32); density=hm.copy()
    # Valid cells intersect content. Padded image area is excluded from loss.
    xx=np.arange(n)*stride; yy=xx[:,None]
    valid=((xx+stride>l)&(xx<l+nw)&(yy+stride>t)&(yy<t+nh))[None].astype(np.float32)
    collision=0
    for x,y in points:
        gx=(x*sx+l)/stride; gy=(y*sy+t)/stride
        ix,iy=int(gx),int(gy)
        if not (0<=ix<n and 0<=iy<n): raise ValueError('point out of image')
        x0,x1=max(0,ix-radius),min(n,ix+radius+1)
        y0,y1=max(0,iy-radius),min(n,iy+radius+1)
        d2=(np.arange(x0,x1)[None,:]-ix)**2+(np.arange(y0,y1)[:,None]-iy)**2
        g=np.exp(-d2/(2*max(.5,radius/2)**2)).astype(np.float32)*valid[0,y0:y1,x0:x1]
        hm[0,y0:y1,x0:x1]=np.maximum(hm[0,y0:y1,x0:x1],g)
        density[0,y0:y1,x0:x1]+=g/max(float(g.sum()),1e-8)
        if mask[0,iy,ix]: collision+=1; continue
        mask[0,iy,ix]=1; off[:,iy,ix]=(gx-ix,gy-iy)
    return {k:torch.from_numpy(v) for k,v in dict(heatmap=hm,offset=off,mask=mask,valid=valid,density=density).items()},collision


def decode(out,meta,threshold=.3,kernel=3,stride=4):
    if kernel not in (1,3,5): raise ValueError('kernel must be 1,3,5')
    scores=out['heatmap'].float().sigmoid()
    sx,sy,l,t,nw,nh=meta
    # Suppress padded cells before pooling; decode one image at a time.
    y=torch.arange(scores.shape[-2],device=scores.device)[:,None]*stride
    x=torch.arange(scores.shape[-1],device=scores.device)[None,:]*stride
    valid=(x+stride>l)&(x<l+nw)&(y+stride>t)&(y<t+nh)
    scores=scores.masked_fill(~valid,-1)
    peaks=F.max_pool2d(scores,kernel,1,kernel//2)
    ys,xs=torch.where((scores[0,0]>=threshold)&(scores[0,0]==peaks[0,0]))
    offsets=out['offset'][0,:,ys,xs].float().clamp(0,.9999)
    px=(xs+offsets[0])*stride; py=(ys+offsets[1])*stride
    keep=(px>=l)&(px<l+nw)&(py>=t)&(py<t+nh)
    return torch.stack(((px[keep]-l)/sx,(py[keep]-t)/sy,scores[0,0,ys[keep],xs[keep]]),dim=1).detach().cpu().numpy()
