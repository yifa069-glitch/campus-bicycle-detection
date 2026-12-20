import csv,io,os,sys,subprocess,time,json,zipfile,hashlib
from pathlib import Path
import numpy as np
z=zipfile.ZipFile(sys.argv[1])
root=Path(sys.argv[2]).resolve()
d=Path(sys.argv[3]).resolve()
d.mkdir(exist_ok=True,parents=True)
rows=list(csv.DictReader(io.StringIO(z.read('样本登记表.csv').decode('utf-8-sig').replace('\r',''))))
assert [r['样本ID'] for r in rows]==[f'C{i:02}' for i in range(1,13)]
for r in rows:
    v=d/(r['样本ID']+'.mp4')
    v.write_bytes(z.read('01_视频/'+r['文件名']))
    r.pop('文件名')
(d/'samples.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
for trial in range(4):
    for r in rows:
        id=r['样本ID']
        for mode,stride,label in [('base',1,'base'),('roi',1,'roi1'),('roi',3,'roi3')]:
            key=f'{id}_{label}_{trial}'
            out=d/(key+'.json')
            if out.exists():continue
            env=dict(os.environ,HAND_MODE=mode,HAND_STRIDE=str(stride),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENCV_FOR_THREADS_NUM='4',PYTHONUTF8='1')
            if trial==0:env['HAND_PREVIEW_DIR']=str(d)
            else:env.pop('HAND_PREVIEW_DIR',None)
            start=time.perf_counter()
            p=subprocess.run([sys.executable,str(root/'recognize.py'),str(d/(id+'.mp4')),str(root/'outputs')],env=env,capture_output=True)
            elapsed=time.perf_counter()-start
            if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-2000:])
            data=json.loads(p.stdout)
            pipe=data['pipeline']
            assert pipe['backend']==mode and pipe.get('stride',1)==stride and int(r['帧数'])==data['decoded_frames'] and data['model_type']=='gru'
            if trial==0:
                arr=np.load(d/'preview.npy',allow_pickle=False)
                assert arr.shape==(int(r['帧数']),2,21,2)
                assert np.isfinite(arr).all((2,3)).sum(0).tolist()==data['hands_per_side']
                np.save(d/(key+'.npy'),arr)
            data.pop('input')
            data.update(id=id,mode=label,trial=trial,wall=elapsed)
            out.write_text(json.dumps(data),encoding='utf8')
            print(key,round(elapsed,2),data['hands_per_side'],flush=True)
