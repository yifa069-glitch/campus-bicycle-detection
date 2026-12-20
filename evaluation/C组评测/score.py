"""Fixed visual adjudication for C01-C12 only. Recheck against review.py if predictions change."""
import sys,json,csv,statistics
from pathlib import Path
import numpy as np
d,out=map(Path,sys.argv[1:3])
def load(stem):
    return json.loads((d/(stem+'.json')).read_text(encoding='utf8'))
def save(name,head,data):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(data)
ids=load('samples')
visible=['..RRRRR...','..LLLLLL..','...RRRRRRR','....LLLLLL','BBBBBBBBBB','BBBBBBBBBB','BBBBBBBBBB','BBBBBBBBBB','..RRRR....','RRRR..RRRR','..........','..........']
# B=both, order L,R. + correct, x wrong side, ? uncertain, ! displaced
judged={
'C04':['- - - - - - - ! - -'],
'C05':['++ '*10,'+ + + + + + - + + +','+ + + + + + - + + +'],
'C06':['++ '*10,'+ + - + - + + - - +','+ + - + - + + - - +'],
'C07':['x+ x+ x+ x+ ?+ ++ ?+ ++ +x ++','+ + + - + - - - - -','+ + - - + + - - - -'],
'C08':['?? +x + ++ ?+ + ++ ++ +x +x','- - - + + + + - - -','- - - + + + + - - -']}
partial={'C01':[27,41],'C02':[26,39,92],'C03':[19],'C04':[27],'C09':[18,37],'C10':[20,41,61]}
modes=['base','roi1','roi3']
audit=[];results=[];runs=[];traces=[];summary=[]
for s,vis in zip(ids,visible):
    id=s['样本ID'];frames=list(map(int,s['抽查帧号(10帧)'].split(';')))
    total=int(s['帧数']); purpose=s['用途']; scene=s['类别']
    gt=[{'B':'LR','.':'-','L':'L','R':'R'}[ch] for ch in vis]
    hands=sum(len(x.strip('-')) for x in gt)
    for j,m in enumerate(modes):
        key=f'{id}_{m}_'
        a=np.load(d/(key+'0.npy'))
        mask=np.isfinite(a).all((2,3))
        pred=[''.join(c for c,b in zip('LR',mask[i]) if b) or '-' for i in frames]
        judge=(judged.get(id,[])+['- '*10]*3)[j].split()
        assert len(judge)==len(frames)==10
        for i,g,p,h in zip(frames,gt,pred,judge):
            assert len(h.strip('-'))==len(p.strip('-')),(id,i,p,h)
            for side,v in zip(p,h):
                if v=='+':assert side in g
            flag='局部入画或截断' if i in partial.get(id,[]) else ('双手重叠' if id in ['C07','C08'] and i!=126 else '')
            audit.append([id,purpose,scene,i,m,g,p,h.replace('+','对').replace('x','错').replace('?','疑').replace('!','偏'),h.count('+'),h.count('x'),h.count('?'),flag])
        count=''.join(judge).count
        correct=count('+');wrong=count('x');uncertain=count('?')
        cycle=[load(key+str(t)) for t in range(4)]
        for t,row in enumerate(cycle):
            assert row['decoded_frames']==total and row['mode']==m and row['trial']==t
            assert not (row['valid_steps']==0 and row['keywords'])
            runs.append([id,m,t,round(row['wall'],5),row['elapsed_seconds'],*row['hands_per_side'],row['valid_steps'],row['pipeline'].get('yolo_calls',0),row['pipeline']['backend']])
        stable=all((x['hands_per_side'],x['valid_steps'],x['pipeline'].get('yolo_calls'))==(cycle[0]['hands_per_side'],cycle[0]['valid_steps'],cycle[0]['pipeline'].get('yolo_calls')) for x in cycle)
        times=[x['wall'] for x in cycle]; wall=statistics.median(times[1:])
        fp=int(mask.any(1).sum()) if not hands else 'N/A'
        note=[]
        if not stable:note.append('轮次有波动')
        if uncertain:note.append(f'存疑{uncertain}手次')
        if count('!'):note.append('定位偏移')
        if wrong:note.append('重复报另一侧')
        if hands and not mask.any():note.append('全片无完整手点')
        results.append([id,m,'7940HX CPU',total,round(wall,4),round(total/wall,3),hands,correct,wrong,fp,'N/A','N/A','N/A','、'.join(note),purpose,scene,round(correct/hands,5) if hands else 'N/A',uncertain,*[round(t,4) for t in times],cycle[0]['pipeline'].get('yolo_calls',0),*cycle[0]['hands_per_side'],cycle[0]['valid_steps']])
    if (d/f'trace_{id}.json').exists():
        trace=load('trace_'+id); arr=np.array(trace['frames'])
        traces.append([id,scene,total,*((arr>0).sum(0).tolist()),int(((arr[:,1]>0)&(arr[:,4]==0)).sum()),str(trace['matches'])])
save('逐帧核对','样本ID 用途 类别 帧号 模式 可见侧 输出侧 输出逐手判定 正确 错侧 存疑 备注',audit)
save('三模式对照','样本ID 版本 设备 帧数 总秒数 FPS 可见手数 正确定位手数 左右错配数 无手误报帧 TP FP FN 异常 用途 类别 定位率 存疑手次 首轮秒 第1次秒 第2次秒 第3次秒 YOLO调用 左手完整帧 右手完整帧 GRU有效步',results)
save('独立运行明细','样本ID 模式 轮次 启动至退出秒 内部秒 左手完整帧 右手完整帧 有效步 YOLO调用 后端',runs)
if len(traces)==12:save('逐帧版丢失环节','样本ID 场景 总帧 有YOLO框帧 有手点候选帧 双肩齐全帧 至少一腕帧 配对成功帧 有候选但零配对帧 与首轮输出可见掩码一致',traces)
for subset in ['验收','调参','合计']:
    for mode in modes:
        block=[r for r in results if (subset=='合计' or r[14]==subset) and r[1]==mode]
        def tot(idx):return sum(r[idx] for r in block if r[idx]!='N/A')
        summary.append([subset,mode,tot(3),tot(6),tot(7),round(tot(7)/tot(6),5),tot(8),tot(17),tot(9),sum(r[3] for r in block if r[6]==0),round(tot(4),4),round(tot(3)/tot(4),3),tot(22)])
save('分组汇总','用途 版本 帧数 可见手次 正确手次 定位率 错侧 存疑 无手误报帧 无手总帧 总秒数 FPS YOLO调用',summary)
assert [a[3] for a in summary]==[60]*3+[56]*3+[116]*3
assert len(audit)==360 and len(runs)==144 and len(results)==36
print(*summary,sep='\n')
