import numpy as np
from scipy.optimize import linear_sum_assignment
class Centerline:
 def __init__(self):
  self.frame=self.count=0
  self.line=np.empty((0,3))
  self.velocity=np.empty((0,2))
  self.memory=None
  self.missed=self.ids=self.hits=np.empty(0,int)
 def _predict(self):
  a=(self.missed<=30)&((self.missed==0)|(self.hits>=2))
  self.line,self.velocity,self.memory,self.missed,self.ids,self.hits=[b[a]for b in(self.line,self.velocity,self.memory,self.missed,self.ids,self.hits)]
  self.velocity[self.missed>0]*=0.72
  self.line[:,0]+=self.velocity[:,0]
  self.line[:,1:]+=self.velocity[:,1:]
 def _associate(self,z,score,features):
  h=np.maximum(1,self.line[:,2]-self.line[:,1])[:,None]
  k=np.maximum(1,z[:,2]-z[:,1])
  q,p,l=np.abs(self.line[:,None]-z).transpose(2,0,1)
  b=(2*q+p+l)/(h+k)
  f=self.missed[:,None]
  c=np.exp(-b/(0.4+0.045*np.minimum(8,f)))
  d=2.5*(self.memory@features.T-0.65)if features.shape[1]else 0.0
  a=c+d-0.6*np.abs(np.log(h/k))+1.1*score-0.9675
  a+=0.22*((f==0)&(self.hits[:,None]>=2))-0.05*np.minimum(f,4)
  n=(score<0.55)&((f>0)|(b>0.4))
  a[(b>1.1+0.1*f)|(score<0.1)|n]=0
  np.maximum(a,0,out=a)
  i,j=linear_sum_assignment(-a)
  e=a[i,j]>0
  i,j=(i[e],j[e])
  o=a[i,j]
  a[i,j]=0
  m=np.maximum(a.max(0,initial=0)[j],a.max(1,initial=0)[i])
  g=np.clip((o-m)/0.2,0.2,1)*np.minimum(1,score[j]/0.6)
  g*=np.clip(2*c[i,j],0.2,1)
  return(i,j,g[:,None])
 def _start(self,z,features):
  n=len(z)
  a=self.count+np.arange(1,n+1)
  self.count+=n
  self.ids=np.r_[self.ids,a]
  self.missed=np.r_[self.missed,np.zeros(n,int)]
  self.hits=np.r_[self.hits,np.ones(n,int)]
  self.line=np.vstack((self.line,z))
  self.velocity=np.vstack((self.velocity,np.zeros((n,2))))
  self.memory=np.vstack((self.memory,features))
  return a
 def step(self,boxes,features=None):
  boxes=np.asarray(boxes,dtype=float).reshape(-1,5)
  if features is None:
   features=np.empty((len(boxes),0),np.float32)
  features=np.asarray(features,dtype=np.float32)
  if features.ndim!=2 or len(features)!=len(boxes):
   raise ValueError('Expected a feature matrix with one row per box')
  if self.memory is None:
   self.memory=np.empty((0,features.shape[1]),np.float32)
  if self.memory.shape[1]!=features.shape[1]:
   raise ValueError('Keep descriptor dimension fixed within a sequence')
  self.frame+=1
  self._predict()
  z=np.column_stack(((boxes[:,0]+boxes[:,2])/2,boxes[:,1],boxes[:,3]))
  i,j,w=self._associate(z,boxes[:,4],features)
  b=z[j]-self.line[i]
  d=np.column_stack((b[:,0],b[:,1:].mean(1)))
  self.velocity[i]+=0.28*w*d/(self.missed[i,None]+1)
  self.line[i]+=0.7*w*b
  self.memory[i]+=0.08*w*features[j]
  self.memory[i]/=np.maximum(1e-08,np.linalg.norm(self.memory[i],axis=1,keepdims=True))
  self.missed+=1
  self.missed[i]=0
  self.hits[i]+=1
  a=np.column_stack((boxes[j,:4],self.ids[i]))
  c=boxes[:,4]>=0.85
  c[j]=False
  if c.any():
   e=self._start(z[c],features[c])
   if self.frame<=2:
    a=np.vstack((a,np.column_stack((boxes[c,:4],e))))
  return a
from itertools import combinations
def _scatter_features(features):
 a=features.var(0)
 if not a.any():
  return features
 b=1/(a+0.25*a.mean())
 return features*np.sqrt(b*(a.sum()/(b@a)))
def _exchange(pred,features,scatter=None):
 if scatter is None:
  scatter=features
 n,c=pred[:,[0,5]].astype(int).T
 d=np.column_stack(((pred[:,1]+pred[:,3])/2,pred[:,2],pred[:,4]))
 e={k:np.flatnonzero(c==k)for k in np.unique(c)}
 e={k:x for k,x in e.items()if len(x)>=12}
 m={k:np.vstack((np.zeros((1,features.shape[1]),np.float32),np.cumsum(scatter[x],axis=0)))for k,x in e.items()}
 def distance(x,y):
  h=d[x,2]-d[x,1]+d[y,2]-d[y,1]
  return np.abs(d[x]-d[y])@[2.0,1.0,1.0]/np.maximum(1.0,h)
 def norm2(v):
  return(v*v).sum(-1)
 def contrast(x,i):
  def average(rows):
   weights=np.exp(-np.arange(len(rows))/24)
   return weights@features[rows]/weights.sum()
  return(average(x[:i][::-1][:120]),average(x[i:i+120]))
 f=[]
 for a,b in combinations(e,2):
  x,y=(e[a],e[b])
  _,i,j=np.intersect1d(n[x],n[y],assume_unique=True,return_indices=True)
  z=(i>=6)&(j>=6)&(i<=len(x)-6)&(j<=len(y)-6)
  z&=distance(x[i],y[j])<0.55
  i,j=(i[z],j[z])
  if not len(i):
   continue
  s,r=(m[a],m[b])
  p,q=(s[i],r[j])
  o=norm2(p+r[-1]-q)/(i+len(y)-j)+norm2(q+s[-1]-p)/(j+len(x)-i)
  o-=norm2(s[-1])/len(x)+norm2(r[-1])/len(y)
  u,v=(x[i-1],y[j-1])
  B=distance(u,y[j])+distance(v,x[i])-distance(u,x[i])-distance(v,y[j])
  o-=4*B
  k=o.argmax()
  l=o[k]-0.003*(len(x)+len(y))
  if l<=0:
   continue
  p,q=contrast(x,i[k])
  r,s=contrast(y,j[k])
  if(p-r)@(s-q)>0:
   f.append((l,n[x[i[k]]],a,b))
 if not f:
  return pred
 w=set()
 g=pred.copy()
 for _,A,a,b in sorted(f,reverse=True):
  if a in w or b in w:
   continue
  t=n>=A
  g[t&(c==a),5]=b
  g[t&(c==b),5]=a
  w.update((a,b))
 return g
def _join(pred,features):
 u,n=np.unique(pred[:,5],return_inverse=True)
 if len(u)<2:
  return pred
 g=[np.flatnonzero(n==i)for i in range(len(u))]
 d=np.stack([features[x].mean(0)for x in g])
 d/=np.maximum(1e-08,np.linalg.norm(d,axis=1,keepdims=True))
 c=d@d.T
 r=np.median(c[~np.eye(len(u),dtype=bool)])
 v=np.column_stack(((pred[:,1]+pred[:,3])/2,pred[:,2],pred[:,4]))
 e=[x[0]for x in g]
 w=[x[-1]for x in g]
 z=pred[e,0][None,:]-pred[w,0][:,None]
 o,s=(v[e],v[w])
 h=o[:,2]-o[:,1]
 k=s[:,2]-s[:,1]
 t=np.abs(s[:,None]-o)@[2.0,1.0,1.0]/np.maximum(1,h+k[:,None])
 l=np.exp(-t/(0.4+0.05*np.maximum(z,0)))
 f=c-r-0.065+0.1*l
 y=np.bincount(n)
 q=(z>0)&(z<=300)&(np.minimum(y[:,None],y)>=3)
 f=np.where(q,np.maximum(0,f),0)
 i,j=linear_sum_assignment(-f)
 m=u.copy()
 for a,b in sorted(zip(i,j),key=lambda pair:e[pair[0]]):
  if f[a,b]>0:
   m[b]=m[a]
 p=pred.copy()
 p[:,5]=m[n]
 return p
def _propose(boxes,features,offsets,order):
 g=Centerline()
 f,b=([],[])
 for t in order:
  j,l=offsets[t:t+2]
  a=g.step(boxes[t],features[j:l])
  if not len(a):
   continue
  i=(a[:,None,:4]==boxes[t][None,:,:4]).all(2)
  if not np.all(i.sum(1)==1):
   raise ValueError('Expected one detection per published box')
  f.append(np.column_stack((np.full(len(a),t),a)))
  b.append(j+i.argmax(1))
 if not f:
  return(np.empty((0,6)),np.empty(0,int))
 if order.step<0:
  f.reverse()
  b.reverse()
 k=np.concatenate(b)
 e=features[k]
 h=_scatter_features(e)
 def correct(p):
  while True:
   revised=_exchange(p,e,h)
   if revised is p:
    return p
   p=revised
 c=correct(np.vstack(f))
 d=_join(c,e)
 if np.array_equal(c[:,5],d[:,5]):
  return(c,k)
 return(correct(d),k)
def _coherence(ids,vectors):
 a=np.argsort(ids,kind='stable')
 c=np.r_[0,1+np.flatnonzero(np.diff(ids[a]))]
 b=np.add.reduceat(vectors[a],c,axis=0,dtype=float)
 return(b*b).sum()
from scipy.sparse import csr_matrix
def _mutual_votes(group,pooled):
 r,s=np.unique(group,return_counts=True)
 b=r[s>=2]
 if len(b)<2 or b[-1]<=b[0]+1:
  return
 a=np.flatnonzero(np.isin(group,b,kind='sort'))
 d=group[a]
 e=np.searchsorted(b,d)
 m=np.empty((len(b),len(a)),int)
 q=np.empty_like(m,dtype=float)
 for k in range(len(b)):
  t=np.flatnonzero(e==k)
  f=pooled[a[t]]@pooled.T
  m[k]=t[f.argmax(axis=0)[a]]
  f.partition(-2,axis=0)
  q[k]=f[-1,a]-f[-2,a]
 o,p,h=([],[],[])
 for k,g in enumerate(b):
  c=np.flatnonzero((q[k]>0)&(g+1<d))
  i=m[k,c]
  n=e[c]
  j=q[n,i]
  l=(m[n,i]==c)&(j>0)
  if l.any():
   o.append(a[i[l]])
   p.append(a[c[l]])
   h.append(np.minimum(q[k,c[l]],j[l]))
 if o:
  return(np.concatenate(o),np.concatenate(p),np.concatenate(h))
def _common_neighbors(links,i,j):
 c=links.getnnz(axis=1)
 e=links.shape[1]
 if min(c.astype(float)@c,e**2)<=1<<20:
  return np.asarray((links@links)[i,j]).ravel()
 b=np.flatnonzero(np.bincount(i,minlength=e))
 k=np.minimum(e,(links@c)[b])
 f=np.r_[0,np.cumsum(k,dtype=np.int64)]
 g=np.empty(len(i),dtype=float)
 a=0
 while a<len(b):
  h=max(a+1,np.searchsorted(f,f[a]+(1<<19),side='right')-1)
  q=np.flatnonzero((i>=b[a])&(i<=b[h-1]))
  d=links[b[a:h]]@links
  g[q]=np.asarray(d[np.searchsorted(b[a:h],i[q]),j[q]]).ravel()
  del d
  a=h
 return g
def _votes(time,ids,vectors,frames):
 l=np.ones(frames,bool)
 m=[]
 for i in np.argsort(np.bincount(time,minlength=frames),kind='stable'):
  if l[i]:
   m.append(i)
   l[max(0,i-8):i+9]=False
 d=np.searchsorted(sorted(m),time,side='right')
 b=np.lexsort((time,ids,d))
 q=(np.diff(d[b])!=0)|(np.diff(ids[b])!=0)
 e=np.r_[0,1+np.flatnonzero(q)]
 o=np.diff(np.r_[e,len(time)])
 r=o>=6
 if not r.any():
  return
 h=b[e+o//2][r]
 c=np.add.reduceat(vectors[b],e,axis=0,dtype=float)[r]
 c/=np.maximum(1e-09,np.linalg.norm(c,axis=1,keepdims=True))
 s=d[h]
 n=len(h)
 g=_mutual_votes(s,c)
 if g is None:
  return
 i,j,w=g
 p=np.bincount(i,w,minlength=n)+np.bincount(j,w,minlength=n)
 w/=np.maximum(p[i],p[j])
 a=csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n))
 a=a+a.T
 k=_common_neighbors(a,i,j)
 f=a.getnnz(axis=1).astype(float)
 w*=k/np.sqrt(f[i]*f[j])
 return(h[i],h[j],w)
def crosscheck(rows,features,frames):
 c=np.array(rows,dtype=float,copy=True)
 e=np.asarray(features,dtype=np.float32)
 if c.ndim!=2 or c.shape[1]!=6 or e.ndim!=2 or(len(e)!=len(c)):
  raise ValueError('Expected six columns and one descriptor per row')
 if not len(c):
  return c
 d,f=c[:,[0,5]].astype(int).T
 if d[0]<0 or d[-1]>=frames or np.any(np.diff(d)<0):
  raise ValueError('Expected sorted video frames')
 r=_votes(d,f,_scatter_features(e),frames)
 if r is None:
  return c
 x,y,w=r
 m=np.column_stack(((c[:,1]+c[:,3])/2,c[:,2],c[:,4]))
 n=m[:,2]-m[:,1]
 def distance(i,j):
  return np.abs(m[i]-m[j])@[2.0,1.0,1.0]/np.maximum(1.0,n[i]+n[j])
 while True:
  l={k:np.flatnonzero(f==k)for k in np.unique(f)}
  g=[]
  for a,b in combinations(l,2):
   p,q=(l[a],l[b])
   if min(len(p),len(q))<12:
    continue
   t,i,j=np.intersect1d(d[p],d[q],assume_unique=True,return_indices=True)
   C=(i>=6)&(j>=6)&(i<=len(p)-6)&(j<=len(q)-6)
   C&=distance(p[i],q[j])<0.55
   if not C.any():
    continue
   t,i,j=(t[C],i[C],j[C])
   z=(f==a).astype(int)-(f==b)
   u=-z[x]*z[y]*w
   A=np.bincount(d[x]+1,u,minlength=frames+1)
   A-=np.bincount(d[y]+1,u,minlength=frames+1)
   h=A.cumsum()[t]
   B=distance(p[i-1],q[j])+distance(q[j-1],p[i])
   B-=distance(p[i-1],p[i])+distance(q[j-1],q[j])
   v=np.where(h>0,h-2*B,-np.inf)
   k=v.argmax()
   if v[k]>1:
    g.append((v[k],t[k],a,b))
  if not g:
   c[:,5]=f
   return c
  s=set()
  for _,D,a,b in sorted(g,reverse=True):
   if a in s or b in s:
    continue
   o=(d>=D)&((f==a)|(f==b))
   f[o]=a+b-f[o]
   s.update((a,b))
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
def track(frames,*,boxes='consensus'):
 if boxes not in('raw','smooth','union','consensus'):
  raise ValueError('Unknown box policy')
 g=list(frames)
 if not g:
  return np.empty((0,6))
 d=[np.asarray(x,float).reshape(-1,5)for x,_ in g]
 e=[np.asarray(x,np.float32)for _,x in g]
 if any((y.ndim!=2 or len(y)!=len(x)or(not y.shape[1])for x,y in zip(d,e))):
  raise ValueError('Expected one nonempty vector per detection')
 c=np.vstack(e)
 h=np.r_[0,np.cumsum([len(x)for x in d])]
 m=range(len(g))
 p,a=_propose(d,c,h,m)
 q,b=_propose(d,c,h,m[::-1])
 k,i,j=np.intersect1d(a,b,assume_unique=True,return_indices=True)
 if len(k):
  f=c[k]
  if _coherence(q[j,5],f)>_coherence(p[i,5],f):
   p,q,a,b,i,j=(q,p,b,a,j,i)
 p=crosscheck(p,c[a],len(g))
 if boxes=='raw':
  return p
 if boxes in('union','consensus'):
  l=np.concatenate([x[:,4]for x in d])
  n=np.ones(len(p),bool)if boxes=='union' else l[a]>=0.55
  n[i]=True
  p=_recover(p,q,i,j,l[b],n)
 return _smooth(p)
