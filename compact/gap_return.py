import numpy as np
from scipy.optimize import linear_sum_assignment
class AdaptiveSegment:
 def __init__(self):
  self.frame=self.count=0
  self.ceiling=None
  self.line=self.speed=np.empty((0,3))
  self.ids=self.age=self.hits=np.empty(0,int)
 def _project(self,z):
  c=self.line[:,None]
  e=self.speed[:,None]*np.minimum(8,self.age+1)[:,None,None]
  if len(c)*len(z)>=1024:
   f=self.age!=0
   if not f.any():
    return np.broadcast_to(c+e,(len(c),len(z),3))
   if np.count_nonzero(f)*2<len(c):
    g=np.broadcast_to(c+e,(len(c),len(z),3)).copy()
    a,b=(c[f],e[f])
    t=((z-a)*b).sum(2)/np.maximum(1,(b*b).sum(2))
    g[f]=a+np.clip(t,0,1)[:,:,None]*b
    return g
  d=((z-c)*e).sum(2)/np.maximum(1,(e*e).sum(2))
  d=np.where(self.age[:,None]==0,1,np.clip(d,0,1))
  return c+d[:,:,None]*e
 def _match(self,z,score):
  e=self._project(z)
  h=np.maximum(1,self.line[:,2]-self.line[:,1])[:,None]
  k=np.maximum(1,z[:,2]-z[:,1])
  d=self.age[:,None]
  b=np.abs(e-z)@[2.0,1.0,1.0]/(h+k)
  c=np.exp(-b/(0.4+0.045*np.minimum(d,8)))
  a=c+1.1*score-0.9675
  a-=0.6*np.abs(np.log(h/k))
  a+=0.22*((d==0)&(self.hits[:,None]>=2))
  a-=0.05*np.minimum(d,4)
  m=(score<0.55)&((d>0)|(b>0.4))
  a[(b>1.1+0.1*d)|(score<0.1)|m]=0
  np.maximum(a,0,out=a)
  i,j=linear_sum_assignment(-a)
  f=a[i,j]>0
  i,j=(i[f],j[f])
  n=a[i,j]
  a[i,j]=0
  g=np.maximum(a.max(0,initial=0)[j],a.max(1,initial=0)[i])
  l=np.clip((n-g)/0.2,0.2,1)*np.minimum(1,score[j]/0.6)
  return(i,j,e[i,j],l[:,None])
 def _start(self,z):
  n=len(z)
  a=self.count+np.arange(1,n+1)
  self.count+=n
  self.ids=np.r_[self.ids,a]
  self.age=np.r_[self.age,np.zeros(n,int)]
  self.hits=np.r_[self.hits,np.ones(n,int)]
  self.line=np.vstack((self.line,z))
  self.speed=np.vstack((self.speed,np.zeros_like(z)))
  return a
 def step(self,boxes,features=None):
  if features is not None:
   raise ValueError('AdaptiveSegment accepts boxes only')
  d=np.asarray(boxes,dtype=float).reshape(-1,5)
  self.frame+=1
  k=(self.age<=30)&((self.age==0)|(self.hits>=2))
  self.line,self.speed,self.ids,self.age,self.hits=[x[k]for x in(self.line,self.speed,self.ids,self.age,self.hits)]
  z=np.column_stack(((d[:,0]+d[:,2])/2,d[:,1],d[:,3]))
  i,j,g,h=self._match(z,d[:,4])
  a=(z[j]-g)*h
  self.line[i]=g+0.7*a
  a[:,1:]=a[:,1:].mean(1,keepdims=True)
  self.speed[i]+=0.28*a/(1+self.age[i,None])
  self.age+=1
  self.age[i]=0
  self.hits[i]+=1
  c=np.column_stack((d[j,:4],self.ids[i]))
  if not len(d):
   return c
  f=d[:,4].max()
  if self.ceiling is None:
   self.ceiling=f
  self.ceiling+=(f-self.ceiling)/20
  b=min(0.85,max(0.55,1-2.5*(1-self.ceiling)))
  e=d[:,4]>=b
  e[j]=False
  if e.any():
   l=self._start(z[e])
   if self.frame<=2:
    c=np.vstack((c,np.column_stack((d[e,:4],l))))
  return c
class GapReturn(AdaptiveSegment):
 def __init__(self):
  super().__init__()
  self.pairs={}
 def step(self,boxes,features=None):
  p,e,l,r=(self.ids,self.line,self.speed,self.age)
  h=super().step(boxes,features)
  m=self.ids[self.age==1]
  if not self.pairs and(not m.size):
   return h
  f={k:i for i,k in enumerate(self.ids)}
  g=set()
  for(a,b),(n,x,u)in list(self.pairs.items()):
   s=self.frame-n
   if s>10 or a not in f or b not in f:
    del self.pairs[a,b]
    continue
   g.update((a,b))
   i,j=(f[a],f[b])
   if self.age[i]or self.age[j]:
    continue
   y=self.line[i]-self.line[j]
   v=self.speed[i]-self.speed[j]
   d=4*(u@v)<-(u@u+v@v)
   if d and y@y>=x@x and(0<x@y<s*(x@v)):
    self.ids[i],self.ids[j]=(b,a)
    q,o=(h[:,4]==a,h[:,4]==b)
    h[q,4],h[o,4]=(b,a)
    del self.pairs[a,b]
  for a in m:
   if a in g:
    continue
   i=np.flatnonzero(p==a)[0]
   c=np.linalg.norm(e-e[i],axis=1)
   c[r!=0]=c[i]=np.inf
   j=c.argmin()
   b=p[j]
   if b in g or c[j]>0.32*(e[i,2]-e[i,1]):
    continue
   self.pairs[a,b]=(self.frame-1,e[i]-e[j],l[i]-l[j])
   g.update((a,b))
  return h
