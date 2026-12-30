"""Protocol metadata only. No reference pose or original image name is available."""
import sys,cv2,resource,time,tarfile,json
from pathlib import Path
import numpy as np
cv2.setNumThreads(1)
s=sys.argv[1]
info=json.loads((Path(s)/'camera.json').read_text())
W,H,w,h,edge=info['size']
fx,fy,cx,cy=info['intrinsics']
source=np.array([[fx,0.,cx],[0.,fy,cy],[0,0,1.]])
K=np.diag([(w+edge*2)/W,(h+edge*2)/H,1])@source
K[:2,2]-=edge
def extract():
    rgb=np.empty((info['n'],h,w),np.uint8)
    with tarfile.open(Path(s)/'rgb.tar') as arch:
        for i,m in enumerate(arch):
            assert m.name==f'{i:06d}.rgb'
            if Path('STOP').exists(): raise SystemExit(130)
            im=cv2.imdecode(np.frombuffer(arch.extractfile(m).read(),np.uint8),1)
            assert im.shape==(H,W,3), (im.shape,H,W)
            if info['dist']:
                im=cv2.undistort(im,source,np.array(info['dist'],float))
            im=cv2.resize(im,(w+2*edge,h+2*edge))[edge:edge+h,edge:edge+w]
            rgb[i]=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        assert i+1==len(rgb)
    return rgb
