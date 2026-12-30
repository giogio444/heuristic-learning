import time
start=time.monotonic()
cpu=time.process_time()
from rgb import K,extract,resource,np,json,Path
from sparse import recover
begin=time.monotonic()
rgb=extract()
m=recover(rgb,K,gap=4)
row=dict(n=len(rgb),keys=len(m['keyframes']),unrefined=int((m['support']==0).sum()),
         support=int(np.median(m['support'])),points=len(m['points']),
         readout=float(m['readout']),wall=time.monotonic()-begin,cold=time.monotonic()-start,
         cpu=time.process_time()-cpu,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
print(row,flush=True)
np.savez('pred.npz',**m)
Path('cost.json').write_text(json.dumps(row))
