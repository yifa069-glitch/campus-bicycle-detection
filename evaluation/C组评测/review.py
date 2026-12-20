"""Render sampled predictions for local visual review. Never include images in public results."""
import cv2, numpy as np, json,sys
from pathlib import Path
d=Path(sys.argv[1])
samples=json.loads((d/'samples.json').read_text(encoding='utf8'))
for s in samples:
    name=s['样本ID']
    if not (d/(name+'_roi3_0.json')).exists() or (d/(name+'.jpg')).exists():continue
    arrays=[np.load(d/f'{name}_{m}_0.npy') for m in ['base','roi1','roi3']]
    frames=list(map(int,s['抽查帧号(10帧)'].split(';')))
    cap=cv2.VideoCapture(str(d/(name+'.mp4')))
    strips=[]
    for i in range(int(s['帧数'])):
        if i not in frames:cap.grab();continue
        ok,a=cap.read()
        assert ok
        cells=[]
        for j,k in enumerate(arrays):
            frame=cv2.resize(a,(198,352),interpolation=cv2.INTER_AREA)
            mark=''
            for side,hand in enumerate(k[i]):
                if not np.isfinite(hand).all():continue
                color=[(0,255,255),(255,100,255)][side]
                mark+='LR'[side]
                for ix in (0,4,8,12,16,20):
                    cv2.circle(frame,tuple(np.rint(hand[ix]*[198,352]).astype(int)),3 if ix==0 else 2,color,-1)
            cv2.putText(frame,str(i)+' '+mark,(4,19),0,.52,(0,250,0),2)
            cells.append(frame)
        strips.append(cells)
    cap.release()
    canvas=np.vstack([np.hstack([r[j] for r in strips]) for j in range(3)])
    cv2.imencode('.jpg',canvas,[1,94])[1].tofile(str(d/(name+'.jpg')))
    print(name, [' '.join(''.join('LR'[q] for q in range(2) if np.isfinite(k[i,q]).all()) or '-' for i in frames) for k in arrays])
