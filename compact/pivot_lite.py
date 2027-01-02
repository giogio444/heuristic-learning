import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from emr.eval.locomotion import human_reference,human_to_robot_scale
def solve(g,c):
 if g.model.nbody!=31 or g.model.nq!=36 or len(c.positions)<3 or(c.fps!=30):
  raise ValueError('Requires the 29-DoF G1 and at least three 30 Hz frames')
 m=g.model
 f=len(c.positions)
 def smooth(signal,r=1.0):
  return gaussian_filter1d(signal,r,axis=0,mode='nearest')if r else signal
 h=human_reference(c)
 o=human_to_robot_scale(h['kp'],g.zero_pose_keypoints())[0]
 S=[s+'_'+k for k in['hip','knee','ankle','shoulder','elbow','wrist']for s in 'lr']
 x=[g.kp_ids[k]for k in S]
 p=np.stack([h['kp'][k]for k in S],1)*o
 K=p[:,:2].mean(1)
 E=smooth(p-K[:,None],0.7)
 u=R.from_matrix(smooth(h['pelvis_rot'],1.1))
 F=u.inv().apply((E[:,6]+E[:,7])/2)
 U=0+0.75*np.arctan2(F[:,0],F[:,2]).clip(-0.4,0.45)
 u=u*R.from_rotvec(U[:,None]*np.array([0.0,1.0,0.0]))
 L=c.rotations[:,c.indices(['LeftFoot','RightFoot'])]@np.eye(3)[[1,2,0]]
 C=np.concatenate([E,E[:,4:6]+0.2*L[...,0],E[:,4:6]+0.2*L[...,2]],1)
 x+=x[4:6]*2
 l=np.eye(16)
 for j in(2,3,4,5,8,9,10,11):
  l[j,j-2]=-(0.9 if j<6 else 0.8)
 l[12:16,4:6]=-np.tile(np.eye(2),(2,1))
 l[4:6]*=1.4
 C=l@C
 x=np.array(x)
 I=np.eye(31)
 for i in range(2,31):
  I[i]+=I[m.body_parentid[i]]
 z,t=np.nonzero(I[x,2:])
 X=R.from_quat(m.body_quat[2:],scalar_first=True).as_matrix()
 F=m.jnt_axis[1:]
 B=np.r_[[-0.312,0,0,0.669,-0.363,0]*2,0,0,0,0.2,0.2,0,0.6,0,0,0,0.2,-0.2,0,0.6,0,0,0]
 d=np.tile(B,(f,1))
 O=0.001
 a=np.zeros((f,31,3))
 r=np.zeros((f,31,3,3))
 r[:,1]=u.as_matrix()
 for i in range(5+1):
  V=X@R.from_rotvec((d[:,:,None]*F).reshape(-1,3)).as_matrix().reshape(f,29,3,3)
  for b in range(2,31):
   W=m.body_parentid[b]
   a[:,b]=a[:,W]+r[:,W]@m.body_pos[b]
   r[:,b]=r[:,W]@V[:,b-2]
  if i==5:
   break
  w=a[:,x]
  w[:,12:14]+=0.2*r[:,[7,13]][:,:,:,0]
  w[:,14:]+=0.2*r[:,[7,13]][:,:,:,2]
  M=w-a[:,[3,9]].mean(1)[:,None]
  N=(C-l@M).reshape(f,-1,1)
  H=(r[:,2:]@F[...,None])[...,0]
  n=np.zeros((f,16,29,3))
  n[:,z,t]=np.cross(H[:,t],w[:,z]-a[:,t+2])
  n-=n[:,:2].mean(1)[:,None]
  J=(l@n.reshape(f,16,-1)).reshape(f,16,29,3).transpose(0,1,3,2).reshape(f,-1,29)
  A=J.transpose(0,2,1)
  Y=np.linalg.solve(A@J+(0.006+O)*np.eye(29),A@N+O*(B-d)[...,None])
  d=np.clip(d+np.clip(Y[...,0],-0.6,0.6),*np.array(g.limits).T)
  d=smooth(d,1.0 if i==5-1 else 0.5)
  if i==5-1:
   d+=0.35*np.gradient(d,axis=0)
   d=np.clip(d,*np.array(g.limits).T)
 P=a[:,[7,13]]
 e=r[:,[7,13],2]
 D=P[:,:,2]-0.036*e[:,:,2]+np.minimum(0.141*e[:,:,0],-0.065*e[:,:,0])-0.036*abs(e[:,:,1])
 T=c.positions[:,c.indices(['LeftFoot','RightFoot','LeftToeBase','RightToeBase']),2]
 Q=np.maximum(0,(T-np.percentile(T,5,axis=0)).min(1)-0.01)*o
 y=smooth(K-a[:,[3,9]].mean(1),1.1)
 y[:,:2]-=y[0,:2]
 y[:,2]=Q-D.min(1)
 v=(u[0].inv()*u[1]).as_rotvec()
 u[0]=u[0]*R.from_rotvec(v*max(0,1-0.1/max(np.linalg.norm(v),1e-06)))
 y[0]=y[1]+np.clip(y[0]-y[1],-0.13,0.13)
 q=np.c_[y,u.as_quat(scalar_first=True),d]
 G=project(g,q.copy())[:,7:]-q[:,7:]
 q[:,7:]+=smooth(G,1.0)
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
