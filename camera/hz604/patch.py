"""Reduce independent detector noise by sharing a patch across every view."""
import cv2
import numpy as np

def align(p,gray):
    # Never split observations of the same landmark across template batches.
    ends=np.cumsum(np.bincount(p.index.indices))
    uv=p.xy.copy()
    begin=0
    while begin < len(ends):
        budget=32768 + (ends[begin-1] if begin else 0)
        end=max(begin+1, np.searchsorted(ends,budget,side='right'))
        block=p.subset(cols=slice(begin,end))
        uv[block.index.data]=refine(*block.edges(),gray)
        begin=end
    return type(p)(p.index,uv)


def refine(t,k,uv,gray):
    a=uv.astype('f')
    patch=np.empty((len(t),9,9),np.float32)
    xy=np.mgrid[-4:5,-4:5][::-1].transpose(1,2,0).astype('f')
    frames,starts=np.unique(t,return_index=True)
    for i,start,end in zip(frames,starts,np.r_[starts[1:],len(t)]):
        image=gray[i]
        use=slice(start,end)
        grid=(a[use,None,None]+xy).reshape(-1,9,2)
        patch[use]=cv2.remap(image,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101).reshape(-1,9,9)
    patch-=patch.mean((1,2),keepdims=True)
    patch/=np.sqrt(64+np.mean(patch**2,(1,2),keepdims=True))
    def interior(x):return x.reshape(len(t),-1)
    y=interior(patch[:,1:-1,1:-1])
    J=np.stack((interior(patch[:,1:-1,2:]-patch[:,1:-1,:-2]),
                interior(patch[:,2:,1:-1]-patch[:,:-2,1:-1])),2)*.5
    template=np.zeros((k.max()+1,y.shape[1]))
    np.add.at(template,k,y)
    error=template[k]/np.bincount(k)[k,None]-y
    JT=J.transpose(0,2,1)
    step=np.linalg.solve(JT@J+np.eye(2)*2,(JT@error[...,None]))[...,0]
    weight=1/(1+(step**2).sum(1)+np.mean(error**2,1))
    out=uv+step*weight[:,None]
    return out
