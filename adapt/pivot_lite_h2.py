import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from emr.eval.locomotion import human_reference,human_to_robot_scale
def solve(g,c):
 m=g.model
 S=m.nq-7
 if S!=31 or len(c.positions)<3 or c.fps!=30:
  raise ValueError('Requires Unitree H2 and at least three 30 Hz frames')
 assert m.nbody==S+2 and np.allclose(m.jnt_pos[1:],0)
 assert np.array_equal(m.jnt_bodyid,np.arange(1,m.nbody))
 assert np.array_equal(g.qpos_adr,np.arange(7,m.nq))
 A=[m.body(name).id for name in g.foot_links]
 V=[g.kp_ids[k]for k in('l_hip','r_hip')]
 e=len(c.positions)
 def smooth(signal,r=1.0):
  return gaussian_filter1d(signal,r,axis=0,mode='nearest')if r else signal
 h=human_reference(c)
 n=human_to_robot_scale(h['kp'],g.zero_pose_keypoints())[0]
 W=[s+'_'+k for k in['hip','knee','ankle','shoulder','elbow','wrist']for s in 'lr']
 x=[g.kp_ids[k]for k in W]
 o=np.stack([h['kp'][k]for k in W],1)*n
 K=o[:,:2].mean(1)
 C=smooth(o-K[:,None],0.7)
 p=R.from_matrix(smooth(h['pelvis_rot'],1.1))
 D=p.inv().apply((C[:,6]+C[:,7])/2)
 Y=0+0.75*np.arctan2(D[:,0],D[:,2]).clip(-0.4,0.45)
 p=p*R.from_rotvec(Y[:,None]*np.array([0.0,1.0,0.0]))
 L=c.rotations[:,c.indices(['LeftFoot','RightFoot'])]@np.eye(3)[[1,2,0]]
 B=np.concatenate([C,C[:,4:6]+0.2*L[...,0],C[:,4:6]+0.2*L[...,2]],1)
 x+=A*2
 f=np.eye(16)
 for j in(2,3,4,5,8,9,10,11):
  f[j,j-2]=-(0.9 if j<6 else 0.8)
 f[12:16,4:6]=-np.tile(np.eye(2),(2,1))
 f[4:6]*=1.4
 B=f@B
 x=np.array(x)
 H=np.eye(m.nbody)
 for i in range(2,m.nbody):
  H[i]+=H[m.body_parentid[i]]
 I=H[x,2:][None,:,:,None]
 rest=R.from_quat(m.body_quat[2:],scalar_first=True).as_matrix()
 D=m.jnt_axis[1:]
 pose={'hip_pitch':-0.312,'knee':0.669,'ankle_pitch':-0.363,'shoulder_pitch':0.2,'shoulder_roll':0.2,'elbow':0.6}
 E = {f'{side}_{j}_joint': Z for side in ('left', 'right') for j, Z in pose.items()}
 E['right_shoulder_roll_joint']*=-1
 z=np.array([E.get(j,0.0)for j in g.joint_names])
 d=np.tile(z,(e,1))
 O=0.001
 a=np.zeros((e,m.nbody,3))
 r=np.zeros((e,m.nbody,3,3))
 r[:,1]=p.as_matrix()
 for i in range(5+1):
  local=rest@R.from_rotvec((d[:,:,None]*D).reshape(-1,3)).as_matrix().reshape(e,S,3,3)
  for b in range(2,m.nbody):
   par=m.body_parentid[b]
   a[:,b]=a[:,par]+r[:,par]@m.body_pos[b]
   r[:,b]=r[:,par]@local[:,b-2]
  if i==5:
   break
  u=a[:,x]
  u[:,12:14]+=0.2*r[:,A][:,:,:,0]
  u[:,14:]+=0.2*r[:,A][:,:,:,2]
  M=u-a[:,V].mean(1)[:,None]
  N=(B-f@M).reshape(e,-1,1)
  G=(r[:,2:]@D[...,None])[...,0]
  l=np.cross(G[:,None],u[:,:,None]-a[:,None,2:])*I
  l-=l[:,:2].mean(1)[:,None]
  J=(f@l.reshape(e,16,-1)).reshape(e,16,31,3).transpose(0,1,3,2).reshape(e,-1,31)
  y=J.transpose(0,2,1)
  step=np.linalg.solve(y@J+(0.006+O)*np.eye(S),y@N+O*(z-d)[...,None])
  d=np.clip(d+np.clip(step[...,0],-0.6,0.6),*np.array(g.limits).T)
  d=smooth(d,1.0 if i==5-1 else 0.5)
  if i==5-1:
   d+=0.35*np.gradient(d,axis=0)
   d=np.clip(d,*np.array(g.limits).T)
 t=np.empty((e,2))
 for k,b in enumerate(A):
  P=g._soles.owner[k]>=0
  ids=g._soles.owner[k,P]
  assert np.all(m.geom_bodyid[ids]==b)
  rot=R.from_quat(m.geom_quat[ids],scalar_first=True)
  U=m.geom_pos[ids]+rot.apply(g._soles.local[k,P])
  Q=r[:,b,2]@U.T-g._soles.radius[k,P]
  t[:,k]=a[:,b,2]+Q.min(1)
 X=c.positions[:,c.indices(['LeftFoot','RightFoot','LeftToeBase','RightToeBase']),2]
 T=np.maximum(0,(X-np.percentile(X,5,axis=0)).min(1)-0.01)*n
 w=smooth(K-a[:,V].mean(1),1.1)
 w[:,:2]-=w[0,:2]
 w[:,2]=T-t.min(1)
 v=(p[0].inv()*p[1]).as_rotvec()
 p[0]=p[0]*R.from_rotvec(v*max(0,1-0.1/max(np.linalg.norm(v),1e-06)))
 w[0]=w[1]+np.clip(w[0]-w[1],-0.13,0.13)
 q=np.c_[w,p.as_quat(scalar_first=True),d]
 F=project(g,q.copy())[:,7:]-q[:,7:]
 q[:,7:]+=smooth(F,1.0)
 return project(g,q)
def project(ev,q):
 m,d=(ev.model,ev.data)
 g,h=np.empty((2,3,m.nv))
 for v in q:
  for _ in range(3):
   ev.set_qpos(v[:3],v[3:7],v[7:])
   mj.mj_comPos(m,d)
   mj.mj_collision(m,d)
   e=np.zeros(31)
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
