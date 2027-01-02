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
def prefers_exchange(x,y):
 return((x+y)**2).sum()<0.4*((x-y)**2).sum()
class Departure(AdaptiveSegment):
 def __init__(self):
  super().__init__()
  self.pending={}
  self.rest={}
 def step(self,boxes,features=None):
  n=super().step(boxes,features)
  t=self.frame
  e={k:i for i,k in enumerate(self.ids)}
  f=set()
  for l,(v,m,c,s)in list(self.pending.items()):
   a,b=l
   x=t-v
   if x>14 or a not in e or b not in e:
    del self.pending[l]
    continue
   f.update(l)
   i,j=(e[a],e[b])
   if x<3 or self.age[i]or self.age[j]:
    continue
   d=self.line[i]-self.line[j]
   if x<10 and np.abs(d)@[2.0,1.0,1.0]<0.8*s:
    continue
   r=self.speed[i]-self.speed[j]
   if prefers_exchange(m+x*c,d)and prefers_exchange(d-x*r,m)and prefers_exchange(c,r):
    self.ids[i],self.ids[j]=(b,a)
    w,u=(n[:,4]==a,n[:,4]==b)
    n[w,4],n[u,4]=(b,a)
   self.rest[a]=self.rest[b]=t+8
   del self.pending[l]
  self.rest={k:y for k,y in self.rest.items()if y>=t}
  g=np.flatnonzero((self.hits>=5)&(self.age==0))
  if len(g)<2:
   return n
  z=self.line[g]
  h=np.maximum(1,z[:,2]-z[:,1])
  o=np.abs(z[:,None]-z)@[2.0,1.0,1.0]/(h[:,None]+h)
  for p,q in zip(*np.nonzero(np.triu(o<0.32,1))):
   i,j=(g[p],g[q])
   a,b=(self.ids[i],self.ids[j])
   if a in f or b in f or a in self.rest or(b in self.rest):
    continue
   self.pending[a,b]=(t,z[p]-z[q],self.speed[i]-self.speed[j],0.5*(h[p]+h[q]))
   f.update((a,b))
  return n
def _scan(frames,offset,order):
 e=Departure()
 b,a=([],[])
 for t in order:
  d=frames[t]
  f=e.step(d)
  if not len(f):
   continue
  c=(f[:,None,:4]==d[None,:,:4]).all(axis=2)
  if not np.all(c.sum(axis=1)==1):
   raise ValueError('Use unique detection coordinates within each frame')
  b.append(np.column_stack((np.full(len(f),t),f)))
  a.append(offset[t]+c.argmax(axis=1))
 if not b:
  return(np.empty((0,6)),np.empty(0,int))
 if order.step<0:
  b.reverse()
  a.reverse()
 return(np.vstack(b),np.concatenate(a))
def _recover(main,other,left,right,score,keep_weak):
 a=np.full(len(other),-1,int)
 a[right]=main[left,5]
 f=[]
 for l in np.unique(other[:,5]):
  c=np.flatnonzero(other[:,5]==l)
  e=c[a[c]>=0]
  if not len(e):
   continue
  for i in c[(a[c]<0)&(score[c]>=0.55)]:
   j=np.searchsorted(e,i)
   b=e[max(0,j-1):j+1]
   if a[b[0]]!=a[b[-1]]:
    continue
   g=np.abs(other[i,0]-other[b,0]).min()
   f.append((g,-score[i],i,a[b[0]]))
 main=main[keep_weak]
 h=set(zip(main[:,0],main[:,5]))
 d=[]
 for _,_,i,k in sorted(f,key=lambda x:x[:2]):
  m=(other[i,0],k)
  if m not in h:
   h.add(m)
   d.append([*other[i,:5],k])
 if d:
  main=np.vstack((main,d))
  main=main[np.argsort(main[:,0],kind='stable')]
 return main
def _smooth(p):
 b=np.lexsort((p[:,0],p[:,5]))
 a=(np.diff(p[b,0])==1)&(np.diff(p[b,5])==0)
 d=1+np.flatnonzero(a[1:]&a[:-1])
 c=p[b,1:5]
 e=p.copy()
 e[b[d],1:5]+=0.25*((c[d-1]+c[d+1])*0.5-c[d])
 return e
def track(frames):
 frames=[np.asarray(d,dtype=float).reshape(-1,5)for d in frames]
 if not frames:
  return np.empty((0,6))
 f=range(len(frames))
 e=np.r_[0,np.cumsum([len(d)for d in frames])]
 p,a=_scan(frames,e,f)
 q,b=_scan(frames,e,f[::-1])
 _,i,j=np.intersect1d(a,b,assume_unique=True,return_indices=True)
 c=np.concatenate([d[:,4]for d in frames])
 g=c[a]>=0.55
 g[i]=True
 return _smooth(_recover(p,q,i,j,c[b],g))
