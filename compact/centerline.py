import numpy as np
from scipy.optimize import linear_sum_assignment
class Centerline:
 def __init__(self,*,confirm_appearance=False):
  self.confirm_appearance=confirm_appearance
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
  d=np.exp(-b/(0.4+0.045*np.minimum(8,f)))
  c=2.5*(self.memory@features.T-0.65)if features.shape[1]else 0.0
  if self.confirm_appearance and self.frame>2 and features.shape[1]:
   c[self.hits==1]=0
  a=d+c-0.6*np.abs(np.log(h/k))+1.1*score-0.9675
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
  g*=np.clip(2*d[i,j],0.2,1)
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
