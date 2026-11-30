import csv
import hashlib
import json
from statistics import mean
from stats import OUT,OLD,data_for,delta,stats,show,write_csv

choice=json.loads((OUT/"discovery/choice.json").read_text())["k"]
assert choice==32
arms=["split-none","allnear-8",f"allnear-{choice}","allnear-128","continuous-none","allfar-128",
      "split-boundary","continuous-boundary","near-128","far-128"]
data,rows,docs=data_for("confirmation",arms)
trunks=[]
for s in range(611,619):
    ref=json.loads((OUT/f"trunks/{s}.json").read_text())
    assert ref["config"]["fseed"]==ref["config"]["seed"]==s
    trunk=OUT/f"trunks/{s}.pt"
    assert str(trunk)==ref["config"]["gckpt"]
    trunks.append(hashlib.sha256(trunk.read_bytes()).hexdigest())
assert len(set(trunks))==8
orig_trunks={hashlib.sha256(__import__('pathlib').Path(json.loads((OLD/f'runs/split-boundary/{s}.json').read_text())['config']['gckpt']).read_bytes()).hexdigest() for s in range(501,509)}
assert not (orig_trunks&set(trunks))
write_csv(OUT/"independent-conditions.csv",rows)
delta_rows=[]
lines=[f"独立确认使用种子 611–618、8 个不同的新训练检查点、{docs} 个后续源文档（与之前两份训练片段的源文档无交集）。",
       "按顺序逐段增加能使用前文的预测目标，所有512个位置继续等权训练。下列为条件性的相邻干预差及配对95%区间。"]
for left,right,name in zip(arms[1:5],arms[:4],("第1–8个位置","第9–32个位置","第33–128个位置","第129–256个位置")):
    v=delta(data,left,right)
    lines.append(name+"　"+show(v))
    for s,val in zip(range(611,619),v):delta_rows.append(dict(seed=s,positions=name,pp=val))
total=delta(data,"continuous-none","split-none")
assert all(abs(sum(r["pp"] for r in delta_rows if r["seed"]==s)-v)<1e-9 for s,v in zip(range(611,619),total))
lines.append("连续减隔断，全程 "+show(total))
lines.append("各段之和等于总差由顺序干预的定义保证。它不是彼此独立的位置权重。")
flags={}
for prefix,full,near,far,cut in (("略过8","continuous-boundary","near-128","far-128","split-boundary"),("全部目标","continuous-none","allnear-128","allfar-128","split-none")):
    for i,unit,lim in ((0,"全程pp",.25),(1,"终点pp",1),(2,"答案bits",.03)):
        for x,y,l in ((full,near,"连续减只救前段"),(far,cut,"只救后段减隔断")):
            v=delta(data,x,y,i)
            m,lo,hi=stats(v,.90)
            flags[prefix+l+unit]=bool(-lim<lo and hi<lim)
            lines.append(f"{prefix}　{l}　{unit}　{m:+.4f} [{lo:+.4f}, {hi:+.4f}]，90% 区间在±{lim}范围内：{flags[prefix+l+unit]}")
write_csv(OUT/"incremental-by-seed.csv",delta_rows)
(OUT/"precision-decisions.json").write_text(json.dumps(flags,indent=2,ensure_ascii=False))
(OUT/"precision.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
