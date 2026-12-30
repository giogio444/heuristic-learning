import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from emr.eval.locomotion import human_reference,human_to_robot_scale
def solve(g,c):
 if g.model.nbody!=31 or g.model.nq!=36 or len(c.positions)<3 or(c.fps!=30):
  raise ValueError('Requires the 29-DoF G1 and at least three 30 Hz frames')
 m=g.model
 l=len(c.positions)
 def smooth(signal,r=1.0):
  return gaussian_filter1d(signal,r,axis=0,mode='nearest')if r else signal
 h=human_reference(c)
 o=human_to_robot_scale(h['kp'],g.zero_pose_keypoints())[0]
 Q=[s+'_'+k for k in['hip','knee','ankle','shoulder','elbow','wrist']for s in 'lr']
 w=[g.kp_ids[k]for k in Q]
 p=np.stack([h['kp'][k]for k in Q],1)*o
 I=p[:,:2].mean(1)
 C=smooth(p-I[:,None],0.7)
 t=R.from_matrix(smooth(h['pelvis_rot'],1.1))
 D=t.inv().apply((C[:,6]+C[:,7])/2)
 T=0+0.75*np.arctan2(D[:,0],D[:,2]).clip(-0.4,0.45)
 t=t*R.from_rotvec(T[:,None]*np.array([0.0,1.0,0.0]))
 K=c.rotations[:,c.indices(['LeftFoot','RightFoot'])]@np.eye(3)[[1,2,0]]
 A=np.concatenate([C,C[:,4:6]+0.2*K[...,0],C[:,4:6]+0.2*K[...,2]],1)
 w+=w[4:6]*2
 f=np.eye(16)
 for j in(2,3,4,5,8,9,10,11):
  f[j,j-2]=-(0.9 if j<6 else 0.8)
 f[12:16,4:6]=-np.tile(np.eye(2),(2,1))
 f[4:6]*=1.4
 A=f@A
 w=np.array(w)
 G=np.eye(31)
 for i in range(2,31):
  G[i]+=G[m.body_parentid[i]]
 H=G[w,2:][None,:,:,None]
 W=R.from_quat(m.body_quat[2:],scalar_first=True).as_matrix()
 D=m.jnt_axis[1:]
 z=np.r_[[-0.312,0,0,0.669,-0.363,0]*2,0,0,0,0.2,0.2,0,0.6,0,0,0,0.2,-0.2,0,0.6,0,0,0]
 d=np.tile(z,(l,1))
 N=0.001
 a=np.zeros((l,31,3))
 r=np.zeros((l,31,3,3))
 r[:,1]=t.as_matrix()
 for i in range(5+1):
  U=W@R.from_rotvec((d[:,:,None]*D).reshape(-1,3)).as_matrix().reshape(l,29,3,3)
  for b in range(2,31):
   V=m.body_parentid[b]
   a[:,b]=a[:,V]+r[:,V]@m.body_pos[b]
   r[:,b]=r[:,V]@U[:,b-2]
  if i==5:
   break
  u=a[:,w]
  u[:,12:14]+=0.2*r[:,[7,13]][:,:,:,0]
  u[:,14:]+=0.2*r[:,[7,13]][:,:,:,2]
  L=u-a[:,[3,9]].mean(1)[:,None]
  M=(A-f@L).reshape(l,-1,1)
  F=(r[:,2:]@D[...,None])[...,0]
  n=np.cross(F[:,None],u[:,:,None]-a[:,None,2:])*H
  n-=n[:,:2].mean(1)[:,None]
  J=(f@n.reshape(l,16,-1)).reshape(l,16,29,3).transpose(0,1,3,2).reshape(l,-1,29)
  y=J.transpose(0,2,1)
  X=np.linalg.solve(y@J+(0.006+N)*np.eye(29),y@M+N*(z-d)[...,None])
  d=np.clip(d+np.clip(X[...,0],-0.6,0.6),*np.array(g.limits).T)
  d=smooth(d,1.0 if i==5-1 else 0.5)
  if i==5-1:
   d+=0.35*np.gradient(d,axis=0)
   d=np.clip(d,*np.array(g.limits).T)
 O=a[:,[7,13]]
 e=r[:,[7,13],2]
 B=O[:,:,2]-0.036*e[:,:,2]+np.minimum(0.141*e[:,:,0],-0.065*e[:,:,0])-0.036*abs(e[:,:,1])
 S=c.positions[:,c.indices(['LeftFoot','RightFoot','LeftToeBase','RightToeBase']),2]
 P=np.maximum(0,(S-np.percentile(S,5,axis=0)).min(1)-0.01)*o
 x=smooth(I-a[:,[3,9]].mean(1),1.1)
 x[:,:2]-=x[0,:2]
 x[:,2]=P-B.min(1)
 v=(t[0].inv()*t[1]).as_rotvec()
 t[0]=t[0]*R.from_rotvec(v*max(0,1-0.1/max(np.linalg.norm(v),1e-06)))
 x[0]=x[1]+np.clip(x[0]-x[1],-0.13,0.13)
 q=np.c_[x,t.as_quat(scalar_first=True),d]
 E=project(g,q.copy())[:,7:]-q[:,7:]
 q[:,7:]+=smooth(E,1.0)
 return project(g,q)
def project(ev,q):
 m,d=(ev.model,ev.data)
 g,h=np.empty((2,3,m.nv))
 for v in q:
  for _ in range(3):
   ev.set_qpos(v[:3],v[3:7],v[7:])
   mj.mj_comPos(m,d)
   mj.mj_collision(m,d)
   e=np.zeros(29)
   for c in d.contact:
    a,b=m.geom_bodyid[c.geom]
    if not min(a,b)or c.dist>=-0.002 or tuple(sorted((a,b)))in ev.excluded_body_pairs:
     continue
    mj.mj_jac(m,d,g,None,c.pos,a)
    mj.mj_jac(m,d,h,None,c.pos,b)
    f=c.frame[:3]@(h-g)[:,6:]
    e+=f*max(0.0,0.001-c.dist-f@e)/(0.002+f@f)
   if not e.any():
    break
   v[7:]=np.clip(v[7:]+e,*ev.limits.T)
 return q
