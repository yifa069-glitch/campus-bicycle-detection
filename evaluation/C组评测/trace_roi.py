"""Diagnostic pass only, excluded from speed measurements."""
import sys,json,csv
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]).resolve()
d=Path(sys.argv[2])
sys.path.insert(0,str(root))
from src import hand_roi as roi
detect,pair=roi.detect,roi.pair
def boxes(*args):
    out=detect(*args)
    record.append([len(out)])
    return out
def match(pose,candidates,size):
    res=pair(pose,candidates,size)
    record[-1].extend([len(candidates),int(np.isfinite(pose[[11,12]]).all()),int(np.isfinite(pose[[15,16]]).all(1).sum()),len(res)])
    return res
roi.detect,roi.pair=boxes,match
for s in json.loads((d/'samples.json').read_text(encoding='utf8')):
    name=s['样本ID']
    record=[]
    k,meta=roi.extract_roi(d/(name+'.mp4'),root/'outputs/models',1)
    a=np.load(d/f'{name}_roi1_0.npy')
    assert len(record)==len(a)
    same=np.array_equal(np.isfinite(k[:,501:].reshape(a.shape)),np.isfinite(a))
    (d/f'trace_{name}.json').write_text(json.dumps(dict(matches=same,frames=record)))
    print(name,same,np.sum(record,0),flush=True)
