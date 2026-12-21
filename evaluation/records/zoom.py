import numpy as np,cv2,json
from pathlib import Path
d=Path(__file__).parent
for s in json.loads((d/'samples.json').read_text(encoding='utf8')):
    name=s['样本ID']
    if not (d/(name+'_roi3_0.json')).exists() or (d/(name+'z.jpg')).exists():continue
    arrays=[np.load(d/f'{name}_{m}_0.npy') for m in ['base','roi1','roi3']]
    frames=list(map(int,s['抽查帧号(10帧)'].split(';')))
    cap=cv2.VideoCapture(str(d/(name+'.mp4')))
    strips=[]
    for i in range(int(s['帧数'])):
        if i not in frames:cap.grab();continue
        ok,a=cap.read()
        cells=[]
        for j,k in enumerate(arrays):
            for side,hand in enumerate(k[i]):
                if not np.isfinite(hand).all():continue
                xy=hand*[720,1280]
                t=max(145,int(np.ptp(xy,axis=0).max()*1.6))
                x,y=(xy.mean(0)-t/2).astype(int)
                x=max(0,min(x,720-t));y=max(0,min(y,1280-t))
                cut=a[y:y+t,x:x+t].copy()
                for ix in (0,4,8,12,16,20):
                    cv2.circle(cut,tuple(np.rint(xy[ix]-[x,y]).astype(int)),max(2,int(t/70)) if ix==0 else max(1,int(t/90)),(0,255,255) if ix==0 else (255,40,235),-1)
                frame=cv2.resize(cut,(162,162))
                cv2.putText(frame,str(i)+' '+'B13'[j]+'LR'[side],(4,16),0,.5,(0,255,0),2)
                strips.append(frame)
    cap.release()
    if strips:
        while len(strips)%7:strips.append(np.zeros_like(strips[0]))
        canvas=np.vstack([np.hstack(strips[i:i+7]) for i in range(0,len(strips),7)])
        cv2.imencode('.jpg',canvas,[1,96])[1].tofile(str(d/(name+'z.jpg')))
        print(name)
