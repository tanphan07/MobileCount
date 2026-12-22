import numpy as np
from scipy.optimize import linear_sum_assignment

def point_matches(pred,gt,radius):
    p=np.asarray(pred,dtype=float).reshape(-1,2); g=np.asarray(gt,dtype=float).reshape(-1,2)
    if len(p)==0 or len(g)==0: return 0
    d=np.linalg.norm(p[:,None]-g[None,:],axis=-1)
    # Large penalty maximizes number of within-radius matches before minimizing distance.
    cost=np.where(d<=radius,d,(min(len(p),len(g))+1)*(radius+1))
    a,b=linear_sum_assignment(cost)
    return int((d[a,b]<=radius).sum())

class Metrics:
    def __init__(self): self.n=self.ae=self.se=self.gt=self.pred=self.tp=self.zero=self.zero_fp=self.collisions=0
    def add(self,pred,gt,radius,collisions=0):
        n,m=len(pred),len(gt); self.n+=1; self.ae+=abs(n-m); self.se+=(n-m)**2; self.gt+=m; self.pred+=n
        self.tp+=point_matches(pred[:,:2],gt,radius); self.zero+=m==0; self.zero_fp+=m==0 and n>0; self.collisions+=collisions
    def result(self):
        div=lambda a,b: a/b if b else None
        return dict(tasks=self.n,mae=div(self.ae,self.n),rmse=(self.se/max(1,self.n))**.5,wape=div(self.ae,self.gt),precision=div(self.tp,self.pred),recall=div(self.tp,self.gt),zero_count_fp_rate=div(self.zero_fp,self.zero),gt_points=self.gt,pred_points=self.pred,grid_collisions=self.collisions)
