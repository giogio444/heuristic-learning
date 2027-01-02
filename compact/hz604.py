import numpy as np
from scipy.sparse import csr_matrix
class Tracks:
 def __init__(self,index,values):
  self.index=index
  self.shape=index.shape
  self.xy=values
 @classmethod
 def from_edges(cls,times,ids,xy,shape):
  a=np.lexsort((ids,times))
  b=csr_matrix((np.arange(1,len(a)+1),(times[a],ids[a])),shape=shape)
  return cls(b,np.vstack(([np.nan,np.nan],xy[a])))
 def __len__(self):
  return self.shape[0]
 def subset(self,rows=slice(None),cols=slice(None)):
  return Tracks(self.index[rows,cols].tocsr(),self.xy)
 def __getitem__(self,rows):
  return self.xy[self.index[rows].toarray()]
 def edges(self):
  a=self.index
  t=np.repeat(np.arange(len(self)),np.diff(a.indptr))
  return(t,a.indices.astype(int),self.xy[a.data])
 def observations(self,cols):
  return self.subset(cols=cols).edges()
 def corrected(self,xy):
  a=self.xy.copy()
  a[self.index.data]=xy
  return Tracks(self.index,a)
import cv2
cv2.setNumThreads(1)
norm=lambda x:np.linalg.norm(x,axis=-1)
def bootstrap(p,K,keep,far=50):
 b=np.flatnonzero(keep&np.isfinite(p[[0,-1],:,0]).all(0))
 if len(b)<10:
  raise ValueError('few-pairs')
 u,v=np.ascontiguousarray(p[[0,-1]][:,b])
 E,m=cv2.findEssentialMat(u,v,K,method=cv2.RANSAC,prob=0.999,threshold=1.1,maxIters=1000)
 if E is None:
  raise ValueError('essential')
 _,r,t,m,_=cv2.recoverPose(E[:3],u,v,K,distanceThresh=far,mask=m)
 P=K@np.eye(3,4)
 Q=K@np.c_[r,t]
 h=cv2.triangulatePoints(P,Q,u.T,v.T)
 a=(m.ravel()>0)&(np.abs(h[3])>1e-09)
 if a.sum()<8:
  raise ValueError('cheirality')
 X=(h[:3,a]/h[3:,a]).T.copy()
 return(b[a],X)
def resect(p,K,ids,X):
 a,b=([],[])
 for c in p[:,ids]:
  d=np.isfinite(c[:,0])
  if d.sum()<6:
   raise ValueError('few-pnp')
  g,w,t,e=cv2.solvePnPRansac(X[d],c[d],K,None,iterationsCount=120,reprojectionError=2.5,confidence=0.999,flags=cv2.SOLVEPNP_EPNP)
  if not g or e is None or len(e)<6:
   raise ValueError('pnp')
  f=np.flatnonzero(d)[e.ravel()]
  w,t=cv2.solvePnPRefineLM(X[f],c[f],K,None,w,t)
  R=cv2.Rodrigues(w)[0].T
  a.append(R)
  b.append(-R@t.ravel())
 return(np.array(a),np.array(b))
def verify(p,K,R,C,minimum=5,strict=False,gate=2.5):
 if hasattr(p,'edges'):
  t,k,u=p.edges()
 else:
  t,k=np.nonzero(np.isfinite(p[...,0]))
  u=p[t,k]
 n=p.shape[1]
 def total(a):
  return np.column_stack([np.bincount(k,weights=y,minlength=n)for y in a.T])
 g=np.c_[u,np.ones(len(u))]@np.linalg.inv(K).T
 v=np.einsum('nij,nj->ni',R[t],g)
 v/=norm(v)[:,None]
 A=np.eye(3)-v[:,:,None]*v[:,None,:]
 for _ in range(1+int(strict)):
  h=total(np.einsum('nij,nj->ni',A,C[t]))
  M=total(A.reshape(-1,9)).reshape(n,3,3)
  X=np.linalg.solve(M+1e-09*np.eye(3),h[...,None])[...,0]
  q=np.einsum('ni,nij->nj',X[k]-C[t],R[t])@K.T
  d=q[:,2]>0
  f=norm(q[:,:2]/np.maximum(1e-10,q[:,2:])-u)
  e=f<gate
  if strict:
   A=A/(1+(f[:,None,None]/2.5)**2)
 c=np.bincount(k,minlength=n)
 b=np.bincount(k[e],minlength=n)>=np.maximum(minimum,0.65*c)
 if strict:
  b[k[~d]]=False
 return(b,X)
def area(p,idx):
 a=p[0,idx]
 a=a[np.isfinite(a[:,0])]
 return cv2.contourArea(cv2.convexHull(a.astype(np.float32)))if len(a)>2 else 0.0
def advance(p,K,R,C,done):
 i,j=max(((a,b)for a in np.flatnonzero(done)for b in[a-1,a+1]if 0<=b<len(p)and(not done[b])),key=lambda ab:np.isfinite(p[list(ab),:,0]).all(0).sum())
 d=np.isfinite(p[[i,j],:,0]).all(0)
 if d.sum()<8:
  raise ValueError('broken-tracks')
 f=np.concatenate([p[[i,j]][:,d],np.ones((2,d.sum(),1))],2)@np.linalg.inv(K).T
 a,b=f/np.linalg.norm(f,axis=2,keepdims=True)
 c=np.ones(len(a))
 for e in[20,8,3,2]:
  U,_,V=np.linalg.svd(a.T*c@b)
  U[:,-1]*=np.linalg.det(U@V)
  Q=U@V
  g=np.linalg.norm(a-b@Q.T,axis=1)*K[0,0]
  c=1/(1+(g/e)**2)
 R[j],C[j]=(R[i]@Q,C[i])
 h=2*i-j
 if 0<=h<len(p)and done[h]:
  C[j]+=C[i]-C[h]
 done[j]=True
def grow(p,K,i,j,keep):
 e,X=bootstrap(p[[i,j]],K,keep,500)
 T=len(p)
 R,C=(np.empty((T,3,3)),np.empty((T,3)))
 a=np.zeros(T,bool)
 while not a.all():
  c=np.isfinite(p[:,e,0]).sum(1)
  d=np.flatnonzero(~a&(c>=8))
  for t in d:
   try:
    g,h=resect(p[[t]],K,e,X)
    R[t],C[t],a[t]=(g[0],h[0],True)
   except(ValueError,cv2.error):
    pass
  if not a[d].any()and a.sum()>=3:
   advance(p,K,R,C,a)
  elif not a[d].any()or a.sum()<3:
   raise ValueError('lost')
  f,b=verify(p[a],K,R[a],C[a],2)
  e=np.flatnonzero(f)
  X=b[f]
 return(R,C,f,b)
from scipy.spatial.transform import Rotation
from scipy import sparse as sp
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve
def skew(v):
 x,y,z=v.T
 o=np.zeros_like(x)
 return np.stack([o,-z,y,z,o,-x,-y,x,o],1).reshape(-1,3,3)
def _jacobian(q,v,f,w):
 J=np.empty((len(q),2,3))
 J[:,:,:2]=np.eye(2)
 J[:,:,2]=-v
 J*=(f/np.maximum(q[:,2:],1e-06))[:,:,None]*w
 A=np.concatenate([J@-skew(q),J],axis=2)
 return(J,A)
def _frozen_blocks(t,m,q,v,f,w,rhs,F):
 c=np.zeros((m,6,6))
 a=np.zeros((m,6,1))
 h=None if F is None else np.zeros((m,6,F.shape[2]))
 for d in range(0,len(t),4096):
  b=slice(d,d+4096)
  _,A=_jacobian(q[b],v[b],f,w[b])
  e=A.transpose(0,2,1)
  np.add.at(c,t[b],e@A)
  np.add.at(a,t[b],e@rhs[b])
  if F is not None:
   np.add.at(h,t[b],e@F[b])
 return(c,a.ravel(),h)
def row_flow(p,t,k,f,R,C,X,height,clock):
 def project(i):
  xyz=np.einsum('ij,ijk->ik',X[k]-C[i],R[i])
  return xyz[:,:2]/np.maximum(xyz[:,2:],1e-06)*f
 a,b=(np.maximum(t-1,0),np.minimum(t+1,len(R)-1))
 c=(project(b)-project(a))/(clock[b]-clock[a])[:,None]
 e=p[2]if isinstance(p,tuple)else p[t,k]
 d=(e[:,1:]+0.5)/height-0.5
 return d*np.clip(c,-height/2,height/2)
def adjust(p,K,R,C,X,steps=8,calibrate=False,strength=0.0,order=3,timestamps=None,height=None,grouped=False,warm=None,lam=0.001,return_lam=False,readout_limit=0.5,freeze=False,scan=None):
 f=K.diagonal()[:2].copy()
 f0=f.copy()
 if isinstance(p,tuple):
  t,k,xy=p
 else:
  t,k=np.nonzero(np.isfinite(p[...,0]))
  xy=p[t,k]
 u=xy-K[:2,2]
 m,n=(len(R),len(X))
 l=np.arange(m)if timestamps is None else np.asarray(timestamps)
 if not np.all(np.diff(l)>0):
  raise ValueError('frame times must increase')
 l=(l-l[0])/np.median(np.diff(l))
 def difference(degree):
  dt=(l[degree:]-l[:-degree])/degree
  return sp.diags([-1/dt,1/dt],[0,1],shape=(m-degree,m-degree+1))
 D=z=difference(1)
 for degree in range(2,order+1):
  z=difference(degree)@z
 speed=D@C
 if strength and(speed[:-1]*speed[1:]).sum()<=0:
  strength=0.0
 def prior(c):
  G=max(1e-12,np.linalg.norm(D@c))
  return np.sqrt(strength*m)*(z@c)/G
 j=height is not None
 i=int(calibrate)+int(j)
 o=np.zeros(i)
 E=np.array(([4.0]if calibrate else[])+([25.0]if j else[]))
 if j:
  O=row_flow(p,t,k,f0,R,C,X,height,l)
  if scan is not None:
   O=scan(t,xy,O)
 counts=np.bincount(k,minlength=n).clip(min=1)
 U=np.maximum(counts-1.5,0.5)
 def evaluate(R,C,X,param):
  q=np.einsum('ij,ijk->ik',X[k]-C[t],R[t])
  pred=q[:,:2]/np.maximum(q[:,2:],1e-06)
  residual=u-pred*f
  if j:
   residual-=param[-1]*O
  N=np.log1p((residual**2).sum(1)/r)
  s=E@np.square(param)
  if grouped:
   penalty=np.log1p(np.bincount(k,weights=N,minlength=n)/U)
   s+=U@penalty
   N+=penalty[k]
  else:
   s+=N.sum()
  s+=np.square(prior(C)).sum()
  return(s,N,q,pred,residual)
 r=2.25
 if warm is not None:
  o[-1]=warm
  e=evaluate(R,C,X,o)[-1]
  r=np.clip(2*np.median(np.sum(e**2,axis=1)),0.25,2.25)
 state=evaluate(R,C,X,o)
 for _ in range(steps):
  s,N,q,v,e=state
  w=np.exp(-0.5*N[:,None,None])
  rhs=e[...,None]*w
  def collect(index,num,x):
   out=np.zeros((num,*x.shape[1:]))
   np.add.at(out,index,x)
   return out
  def damp(H):
   ix=np.arange(H.shape[1])
   H[:,ix,ix]*=1+lam
   H[:,ix,ix]+=1e-08
   return H
  def diagonal(blocks):
   return bsr_matrix((blocks,np.arange(m),np.arange(m+1)))
  F=None
  if i:
   cols=([v*f]if calibrate else[])+([O]if j else[])
   F=np.stack(cols,axis=2)*w
  if freeze:
   normal,g,h=_frozen_blocks(t,m,q,v,f,w,rhs,F)
   S=diagonal(damp(normal))
   if i:
    h=h.reshape(6*m,i)
  else:
   J,A=_jacobian(q,v,f,w)
   At=A.transpose(0,2,1)
   S=diagonal(damp(collect(t,m,At@A)))
   g=collect(t,m,At@rhs).ravel()
   B=J@R[t].transpose(0,2,1)
   Bt=B.transpose(0,2,1)
   inv=np.linalg.inv(damp(collect(k,n,Bt@B)))
   b=collect(k,n,Bt@rhs)
   perm=np.lexsort((t,k))
   row=np.r_[0,np.bincount(k,minlength=n).cumsum()]
   def blocks(data):
    return bsr_matrix((data,t[perm],row),shape=(3*n,6*m))
   cross=(Bt@A)[perm]
   W=blocks(cross)
   left=blocks(inv[k[perm]]@cross).T
   S=S-left@W
   g-=left@b.ravel()
  S=S.tocsc()
  if strength:
   T=diagonal(np.concatenate([np.zeros_like(R),R],axis=2))
   P=sp.kron(z,sp.eye(3))@T
   Q=sp.kron(D,sp.eye(3))@T
   x=(z@C).ravel()
   y=(D@C).ravel()
   G=max(1e-24,y@y)
   ratio=x@x/G
   V=r*strength*m/G
   u1,u2=(P.T@x,Q.T@y)
   low=np.column_stack((u1,u2))*np.sqrt(V/G)
   border=np.array([[ratio,1.0],[1.0,0.0]])
   S=sp.bmat([[S+V*(P.T@P),low],[low.T,border]],format='csc')
   g=np.r_[g+V*(u1-ratio*u2),0.0,0.0]
  if i:
   if not freeze:
    h=collect(t,m,At@F).reshape(6*m,i)
   L=F.reshape(-1,i)
   H=L.T@L
   H+=np.diag(lam*H.diagonal()+r*E)
   grad=L.T@rhs.ravel()-r*E*o
   if not freeze:
    Bf=collect(k,n,Bt@F)
    M=Bf.reshape(-1,i).T
    h-=left@M.T
    H-=M@(inv@Bf).reshape(-1,i)
    grad-=M@(inv@b).ravel()
   if strength:
    h=np.pad(h,((0,2),(0,0)))
   S=sp.bmat([[S,h],[h.T,H]],format='csc')
   g=np.r_[g,grad]
  d=spsolve(S,g,permc_spec='NATURAL')
  if np.linalg.norm(S@d-g)>1e-06*(1+np.linalg.norm(g)):
   raise ValueError('linear-residual')
  saved=f.copy()
  a=o.copy()
  if i:
   a+=np.clip(d[-i:],-0.25,0.25)
   if j:
    a[-1]=np.clip(a[-1],-readout_limit,readout_limit)
   if calibrate:
    f=f0*np.exp(a[0])
   if not freeze:
    b=b-Bf@(a-o)[:,None]
   d=d[:-i]
  if strength:
   d=d[:-2]
  dX=0.0 if freeze else(inv@(b-(W@d).reshape(n,3,1)))[...,0]
  w,v=np.split(d.reshape(m,6),2,axis=1)
  R1=R@Rotation.from_rotvec(-w).as_matrix()
  C1=C-(R1@v[...,None])[...,0]
  I=evaluate(R1,C1,X+dX,a)
  if I[0]<s:
   o=a
   R,C,X,state=(R1,C1,X+dX,I)
   lam=max(1e-07,lam/3)
   if s-I[0]<s*1e-05:
    break
  else:
   f=saved
   lam*=10
 Y=(R,C,X)
 if calibrate:
  Y+=(float(f[0]),)
 Z=Y+((float(o[-1]),)if j else())
 return Z+(lam,)if return_lam else Z
def velocities(gray,keys):
 def selected(indices):
  frames=keys[indices]
  gap=np.median(np.diff(frames))
  def scan(t,xy,drift):
   bounds=np.searchsorted(t,np.arange(len(frames)+1))
   for i,frame in enumerate(frames):
    region=slice(bounds[i],bounds[i+1])
    if frame==0 or frame==len(gray)-1 or region.start==region.stop:
     continue
    u=np.ascontiguousarray(xy[region],dtype=np.float32)
    def follow(other):
     v,ok,e=cv2.calcOpticalFlowPyrLK(gray[frame],gray[other],u,None,winSize=(15,15),maxLevel=2)
     return(v,(ok.ravel()==1)&(e.ravel()<22))
    a,left=follow(frame-1)
    b,right=follow(frame+1)
    valid=left&right
    row=(u[:,1:]+0.5)/gray.shape[1]-0.5
    shift=0.5*gap*row*(b-a)
    drift[region][valid]=shift[valid]
   return drift
  return scan
 return selected
import cv2,numpy as np
cv2.setNumThreads(1)
def sift(rgb,cam):
 o=cv2.SIFT_create(nfeatures=850,contrastThreshold=0.016)
 h=[o.detectAndCompute(x,None)for x in rgb]
 if any((x is None or len(x)<2 for _,x in h)):
  raise ValueError('no texture')
 w=[np.array([p.pt for p in f])for f,_ in h]
 m=[np.sqrt(d/d.sum(1,keepdims=True))for _,d in h]
 e=max(map(len,m))
 del h
 l=[]
 n=len(rgb)
 F=sorted(set(range(0,n,8))|{n-1})
 q=[(i,i+g)for g in(1,2,4,8,12,16)for i in range(n-g)]
 q.extend(((i,j)for j in F for i in F if j-i>16))
 for i,j in q:
  u,v,r=correspondences(m[i],m[j])
  l.append((r,i*e+u,j*e+v))
 y,B,s=map(np.concatenate,zip(*l))
 del l,m
 E=np.lexsort((s,B,y))
 c={}
 for i in E:
  a,b=(int(B[i]),int(s[i]))
  C=c.get(a,{a//e:a})
  D=c.get(b,{b//e:b})
  if C is D or C.keys()&D.keys():
   continue
  c[a],c[b]=(C,D)
  if len(C)<len(D):
   C,D=(D,C)
  C.update(D)
  for k in D.values():
   c[k]=C
 A=[g for k,g in c.items()if len(g)>=3 and k==min(g.values())]
 G=[(i,k,H%e)for k,g in enumerate(A)for i,H in g.items()]
 t,k,j=np.asarray(G).T
 I=np.array([w[i][z]for i,z in zip(t,j)])
 return Tracks.from_edges(t,k,I,(n,len(A)))
def focal_from_tracks(p,w,h):
 cv2.setRNGSeed(47)
 c=float(max(w,h))
 k=[(w-1)/2,(h-1)/2]
 d=[]
 f=np.geomspace(0.45,1.75,81)
 e=np.eye(3)*np.c_[f,f,np.ones_like(f)][:,:,None]
 for g in(4,8,16):
  for i in range(0,len(p)-g,4):
   v=(p[[i,i+g]]-k)/c
   j=np.isfinite(v[:,:,0]).all(0)
   if j.sum()<25:
    continue
   a,b=np.ascontiguousarray(v[:,j],dtype=np.float32)
   F,m=cv2.findFundamentalMat(a,b,cv2.FM_RANSAC,1.5/c,0.999,1000)
   if F is None or F.shape!=(3,3)or m.sum()<20:
    continue
   s=np.linalg.svd(e@F@e,compute_uv=False)
   d.append((s[:,0]-s[:,1])/(s[:,0]+s[:,1]))
 if not d:
  return c
 l=np.sqrt(np.array(d)**2+0.005**2)
 return float(c*f[np.argmin(np.mean(np.minimum(l,0.08),0)+0.01*np.log(f)**2)])
def correspondences(a,b):
 d=a@b.T
 c=np.arange(len(a))
 x=d.argmax(1)
 d[c,x]=-np.inf
 y=d.argmax(1)
 e=np.linalg.norm(a-b[x],axis=1)
 f=np.linalg.norm(a-b[y],axis=1)
 g=e<0.75*f
 return(c[g],x[g],e[g]/f[g])
def align(p,gray):
 b=np.cumsum(np.bincount(p.index.indices))
 f=p.xy.copy()
 a=0
 while a<len(b):
  d=32768+(b[a-1]if a else 0)
  e=max(a+1,np.searchsorted(b,d,side='right'))
  c=p.subset(cols=slice(a,e))
  f[c.index.data]=refine(*c.edges(),gray)
  a=e
 return type(p)(p.index,f)
def refine(t,k,uv,gray):
 a = uv.astype('f')
 b=np.empty((len(t),9,9),np.float32)
 r = np.mgrid[-4:5, -4:5][::-1].transpose(1, 2, 0).astype('f')
 g,d=np.unique(t,return_index=True)
 for i,j,p in zip(g,d,np.r_[d[1:],len(t)]):
  l=gray[i]
  m=slice(j,p)
  n=(a[m,None,None]+r).reshape(-1,9,2)
  b[m]=cv2.remap(l,n,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101).reshape(-1,9,9)
 b-=b.mean((1,2),keepdims=True)
 b/=np.sqrt(64+np.mean(b**2,(1,2),keepdims=True))
 def interior(x):
  return x.reshape(len(t),-1)
 y=interior(b[:,1:-1,1:-1])
 J=np.stack((interior(b[:,1:-1,2:]-b[:,1:-1,:-2]),interior(b[:,2:,1:-1]-b[:,:-2,1:-1])),2)*0.5
 c=np.zeros((k.max()+1,y.shape[1]))
 np.add.at(c,k,y)
 e=c[k]/np.bincount(k)[k,None]-y
 q=J.transpose(0,2,1)
 h=np.linalg.solve(q@J+np.eye(2)*2,q@e[...,None])[...,0]
 f=1/(1+(h**2).sum(1)+np.mean(e**2,1))
 o=uv+h*f[:,None]
 return o
def polar(m):
 u,_,v=np.linalg.svd(m)
 u[...,:,-1]*=np.linalg.det(u@v)[...,None]
 return u@v
def stitch(maps,p):
 T=maps[-1][0]+len(maps[-1][1])
 R,C,w=(np.zeros((T,3,3)),np.zeros((T,3)),np.zeros(T))
 D=np.full((len(maps[0][1]),p.shape[1]),np.nan)
 k,n=([],0)
 for i,r,c,m,X in maps:
  if i>n:
   j=i-n
   D[:-j]=D[j:]
   D[-j:]=np.nan
  n=i
  o=((X-c[:,None])@r)[...,2]
  f=slice(i,i+len(r))
  if hasattr(p,'subset')and p.shape[1]>8*len(m):
   h=np.isfinite(p.subset(rows=f,cols=m)[:][...,0])
  else:
   h=np.isfinite(p[f][:,m,0])
  d=np.where(h&(o>0),o,np.nan)
  b=w[f]>0
  if b.any():
   q=polar(R[f][b])
   Q=polar((q@r[b].transpose(0,2,1)).sum(0))
   r,c=(Q@r,c@Q.T)
   a=C[f][b]/w[f][b,None]
   x,y=(c[b]-c[b].mean(0),a-a.mean(0))
   e=norm(y).sum()/max(1e-09,norm(x).sum())
   l=D[:,m][b]/d[b]
   if np.isfinite(l).sum()>20:
    e=np.nanmedian(l)
   c=(c-c[b].mean(0))*e+a.mean(0)
  else:
   e=1/np.nanmedian(d)
   c=c*e
  k.append(e)
  g=np.hanning(len(r)+2)[1:-1]
  R[f]+=g[:,None,None]*r
  C[f]+=g[:,None]*c
  w[f]+=g
  D[:,m]=np.where(np.isfinite(d),d*e,D[:,m])
 return(polar(R),C/w[:,None],k)
from dataclasses import dataclass
from scipy.spatial.transform import Rotation,Slerp
@dataclass
class Map:
 rotation:np.ndarray
 center:np.ndarray
 points:np.ndarray
 tracks:np.ndarray
 calibration:np.ndarray
 interpolated:np.ndarray
 readout:float=0.0
 def save(self,prefix,timestamps=None):
  if timestamps is None:
   timestamps=np.arange(len(self.center))
  q=Rotation.from_matrix(self.rotation).as_quat()
  np.savetxt(str(prefix)+'.txt',np.c_[timestamps,self.center,q],fmt='%.10g')
  np.savez_compressed(str(prefix)+'.npz',**vars(self))
def observed(p):
 a=np.flatnonzero(np.diff(p.index.indptr)>=8)
 if not len(a)or a[0]!=0 or a[-1]!=len(p)-1:
  return np.arange(len(p))
 for i,j in zip(a,a[1:]):
  if j-i>3 and(np.isfinite(p[[i,j]][:,:,0].sum(0)).sum()<12 or j-i>8):
   raise ValueError('unsupported gap')
 return a
def fill(ix,R,C):
 t=np.arange(ix[-1]+1)
 if len(t)==len(ix):
  return(R,C)
 return(Slerp(ix,Rotation.from_matrix(R))(t).as_matrix(),np.stack([np.interp(t,ix,x)for x in C.T],1))
def select(p,K,pairs=None):
 b=None
 cv2.setRNGSeed(47)
 a=len(p)-1
 for i,j in pairs or[(0,a),(a//4,3*a//4),(0,a//2),(a//2,a),(3*a//8,5*a//8)]:
  f=norm(p[j]-p[i])>2
  if f.sum()<12:
   continue
  try:
   R,C,_,_=grow(p,K,i,j,f)
   k,X=verify(p,K,R,C,3)
  except(ValueError,cv2.error,np.linalg.LinAlgError):
   continue
  if k.sum()<10:
   continue
  c=np.mean([area(g[None],k)for g in p])
  h=norm(np.diff(R,axis=0).reshape(-1,9)).max()
  e=np.sqrt(k.sum())
  d=c*e/(1+(h/0.35)**2)
  if b is None or d>b[0]:
   b=(d,R,C,k,X[k])
 return b
def baseline(p,K):
 m=np.linalg.inv(K)
 c=[]
 for i in range(0,len(p)-8,8):
  h=p[[i,i+8]]
  e=np.isfinite(h[:,:,0]).all(0)
  if e.sum()<12:
   continue
  g=np.concatenate((h[:,e],np.ones((2,e.sum(),1))),2)@m.T
  a,b=g/norm(g)[...,None]
  d=np.ones(len(a))
  for f in(8.0,2.5,2.5,2.5):
   u,_,v=np.linalg.svd(a.T*d@b)
   u[:,-1]*=np.linalg.det(u@v)
   j=K[0,0]*norm(a@u@v-b)
   d=1/(1+(j/f)**2)
  c.append(np.median(j))
 return np.median(c)if c else np.inf
def windows(p,K,height,clock):
 h=16 if len(p)>=33 and baseline(p,K)<2.5 else 8
 c=min(len(p),2*h+1)
 g=np.linspace(0,len(p)-c,1+int(np.ceil((len(p)-c)/h))).round().astype(int)
 for i in g:
  d=p[i:i+c]
  j=np.flatnonzero(np.isfinite(d[...,0]).sum(0)>=3)
  e=select(d[:,j],K)
  if e is None:
   f=np.linspace(0,c-1,5).round().astype(int)
   k=[(a,b)for a in f for b in f if 0<b-a<c//2]
   e=select(d[:,j],K,k)
   if e is None:
    raise ValueError(f'No supported world in window at frame {i}')
  _,R,C,m,X=e
  l=j[m]
  R,C,X,_=adjust(d[:,l],K,R,C,X,height=height,strength=10.0,timestamps=clock[i:i+c])
  yield(i,R,C,l,X)
def repair(p,K,maps):
 def parallax(C,X):
  spread=np.mean(norm(C-C.mean(0)))
  depth=np.median(norm(X-C.mean(0)))
  return K[0,0]*spread/max(depth,1e-09)
 h=False
 n=[(a,a+1)for a in range(len(maps)-1)]
 for y,v in n+[(b,a)for a,b in reversed(n)]:
  i,r,c,e,w=maps[y]
  j,m,u,g,q=maps[v]
  k=np.arange(j,j+len(r))
  l=k-i
  d=(l>=0)&(l<len(r))
  s=parallax(c[l[d]],w)
  t=parallax(u[d],q)
  o=r[l[d]]@m[d].transpose(0,2,1)
  f=np.linalg.norm(o[-1]-o[0])>0.2
  if t<=max(2.5,3*s)and(not(f and len(e)>len(g))):
   continue
  R,C=(np.empty_like(r),np.empty_like(c))
  R[d],C[d]=(r[l[d]],c[l[d]])
  try:
   R[~d],C[~d]=resect(p[k[~d]],K,e,w)
   x,X=verify(p[k],K,R,C,3)
  except(ValueError,cv2.error,np.linalg.LinAlgError):
   continue
  if f and x.sum()<=len(g):
   continue
  if x[e].sum()>max(12,len(np.intersect1d(g,e))):
   maps[v]=(j,R,C,np.flatnonzero(x),X[x])
   h|=bool(f)
 return(maps,h)
def seed_map(p,K):
 b=np.isfinite(p[...,0]).sum(0)
 e=np.nansum(p,0)/b.clip(min=1)[:,None]
 f=np.nansum((p-e)**2,axis=(0,2))
 d=f>b*2.5**2
 if b[d].sum()*2>=b.sum():
  return
 j=np.flatnonzero(d)
 v=p[:,j]
 c=[]
 for g in(8,4,2,1):
  if g<len(v):
   n=(norm(v[g:]-v[:-g])>2).sum(1)
   i=n.argmax()
   if n[i]>=12:
    c.append((i,i+g))
 if not c:
  return
 h=select(v,K,c)
 if h is None:
  return
 _,R,C,_,_=h
 a=np.full_like(p,np.nan)
 a[:,j]=v
 return(a,R,C)
def solve(p,width,height,calibration=None,scan=None):
 if len(p)<6:
  raise ValueError('Need at least six frames')
 j=observed(p)
 if len(j)!=len(p):
  p=p.subset(rows=j)
 a=calibration is None
 if a:
  f=focal_from_tracks(p,width,height)
  K=np.array([[f,0,(width-1)/2],[0,f,(height-1)/2],[0,0,1.0]])
 else:
  K=np.asarray(calibration,dtype=float).copy()
 c=False
 try:
  h=list(windows(p,K,height,j))
 except ValueError:
  m=seed_map(p[:],K)
  if m is None:
   raise
  i,R,C=m
  t,k=np.nonzero(np.isfinite(i[...,0]))
  p=p.from_edges(t,k,i[t,k],p.shape)
 else:
  h,c=repair(p,K,h)
  R,C,_=stitch(h,p)
 l,X=verify(p,K,R,C,3,strict=True)
 if l.sum()<8:
  raise ValueError('Insufficient points for global adjustment')
 R,C,X[l],g,q=adjust(p.observations(l),K,R,C,X[l],steps=4,return_lam=True,grouped=True,strength=10.0,timestamps=j,height=height)
 b=adjust(p.observations(l),K,R,C,X[l],steps=8 if a else 6,lam=q,calibrate=a,grouped=True,warm=g,scan=None if scan is None else scan(j),strength=10.0,timestamps=j,height=height)
 R,C,X=b[:3]
 if c and(not a):
  for o in(12.0,5.0,2.5):
   e,n=verify(p,K,R,C,3,strict=True,gate=o)
   if e.sum()<8:
    break
   b=adjust(p.observations(e),K,R,C,n[e],steps=10,grouped=True,strength=10.0,warm=b[-1],lam=1e-07,scan=None if scan is None else scan(j),height=height,timestamps=j)
   R,C,X=b[:3]
   l=e
 if a:
  K[0,0]=K[1,1]=b[3]
 R,C=fill(j,R,C)
 d=np.ones(len(R),bool)
 d[j]=False
 return Map(R,C,X,np.flatnonzero(l),K,d,b[-1])
from pathlib import Path
import time
def project(X,K,R,C):
 q=(X-C)@R@K.T
 return q[:,:2]/np.maximum(q[:,2:],1e-08)
def track(gray,a,i,p,X,pred):
 j=np.isfinite(p[:,0])&(pred>1).all(1)&(pred<np.array(gray[i].shape[::-1])-2).all(1)
 if not j.any():
  return(np.empty(0,int),p[:0])
 k=np.flatnonzero(j)
 e=pred[k]/15
 f=norm(e-np.floor(e)-0.5).argsort()
 g=e[f].astype(int)
 l=g[:,0]+(gray[i].shape[1]//15+1)*g[:,1]
 d=np.unique(l,return_index=True)[1]
 j=k[f[d]]
 u=np.ascontiguousarray(p[j],np.float32)
 v=np.ascontiguousarray(pred[j],np.float32)
 m=dict(winSize=(15,15),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
 y,s,c=cv2.calcOpticalFlowPyrLK(gray[a],gray[i],u,v,**m)
 z,b,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[a],y,u.copy(),**m)
 h=(s&b).ravel().astype(bool)&(norm(z-u)<1)&(c.ravel()<22)
 return(j[h],y[h].astype(float))
def rescue(X,uv,K,R,C,span):
 if len(X)<8 or np.median(norm(project(X,K,R,C)-uv))<=4:
  return(R,C)
 b,w,t,a=cv2.solvePnPRansac(X,uv,K,None,iterationsCount=80,reprojectionError=3.0,confidence=0.999,flags=cv2.SOLVEPNP_EPNP)
 if not b or len(a)<8:
  return(R,C)
 j=a.ravel()
 w,t=cv2.solvePnPRefineLM(X[j],uv[j],K,None,w,t)
 q=cv2.Rodrigues(w)[0].T
 h=-q@t.ravel()
 return(q,h)if norm(h-C)<=span else(R,C)
def recover(rgb,calibration=None,*,gap):
 h,w=rgb[0].shape
 f=np.unique(np.r_[np.arange(0,len(rgb),gap),len(rgb)-1])
 x=time.monotonic()
 p=sift(rgb[f],[])
 p=align(p,rgb[f])
 q=time.monotonic()
 c=solve(p,w,h,calibration,scan=velocities(rgb,f))
 K=c.calibration
 n=time.monotonic()
 R,C=fill(f,c.rotation,c.center)
 X=c.points
 G=p.subset(cols=c.tracks)
 H=rgb
 g=[None]*len(rgb)
 for j,i in enumerate(f):
  e=G[j][0]
  d=np.flatnonzero(np.isfinite(e[:,0]))
  g[i]=(d,e[d])
 for j,(a,b)in enumerate(zip(f,f[1:])):
  if Path('STOP').exists():
   raise SystemExit(130)
  for i in range(a+1,b):
   I=project(X,K,R[i],C[i])
   B=[track(H,k,i,G[l][0],X,I)for l,k in[(j,a),(j+1,b)]]
   J,y=map(np.concatenate,zip(*B))
   D=X[J]
   d,L,F=np.unique(J,return_inverse=True,return_counts=True)
   s=np.zeros((len(d),2))
   np.add.at(s,L,y)
   g[i]=(d,s/F[:,None])
   E=project(D,K,R[b],C[b])-project(D,K,R[a],C[a])
   y-=c.readout*((y[:,1:]+0.5)/h-0.5)*E
   R[i],C[i]=rescue(D,y,K,R[i],C[i],0.5*norm(C[b]-C[a]))
 A=[len(u)for u,_ in g]
 t=np.repeat(np.arange(len(g)),A)
 k,N=map(np.concatenate,zip(*g))
 v=(t,k,N)
 del g
 M=np.median(np.diff(f))
 R,C,X,m=adjust(v,K,R,C,X,steps=2,strength=10.0,height=h,grouped=True,freeze=True,warm=M*c.readout,readout_limit=1.0)
 o=N-m*row_flow(v,t,k,K.diagonal()[:2],R,C,X,h,np.arange(len(R)))
 z=np.einsum('ni,nij->nj',X[k]-C[t],R[t])
 O=z[:,:2]/np.maximum(z[:,2:],1e-08)*K.diagonal()[:2]+K[:2,2]
 r=np.bincount(t[norm(O-o)<3.0],minlength=len(rgb))
 print('stages',q-x,n-q,time.monotonic()-n,flush=True)
 return dict(rotation=R,center=C,points=X,keyframes=f,support=r,calibration=K,tracks=c.tracks,readout=m/M)
