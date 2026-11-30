from pathlib import Path
import csv
import json

import numpy as np
from scipy.stats import t

DIR=Path(__file__).resolve().parent
OLD=DIR.parent/"v-update-geometry/constant-heads"
WIDTHS=(320,384)
SEEDS=tuple(range(6201,6209))
NAMES={"front8":"仅切口后第 1–8 次","later8":"仅切口后第 65–72 次","except8":"除前 8 次以外的位置","momentum":"所有位置"}
def read(file):
    return json.loads(file.read_text())
def ci(values,coverage=.95,n=2):
    x=np.asarray(values)
    mean=x.mean()
    margin=t.ppf((1+coverage)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return f"{mean:+.{n}f} [{mean-margin:+.{n}f}, {mean+margin:+.{n}f}]"
def score(raw,ix):
    probes=[raw["probes"][str(step)] for step in range(0,129,8)]
    hits=np.array([np.array(list(r["per_fact_ok"]))[ix]=="1" for r in probes]).mean(1)*100
    bits=np.array([np.array(r["per_fact_bits"])[ix].mean() for r in probes])
    return np.array([(hits[:-1]+hits[1:]).mean()/2,hits[-1],(bits[:-1]+bits[1:]).mean()/2,raw["val_loss"]])
def save(name,rows):
    with (DIR/name).open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def main():
    audit=read(DIR/"replay.json")
    rows=[];checks=[];traces=[]
    for seed in SEEDS:
        anchor=DIR if audit["replay_all"] else OLD
        ctrl={w:read(anchor/f"{seed}-{w}-none.json") for w in WIDTHS}
        ix=np.flatnonzero(np.logical_and.reduce([np.array(list(r["probes"]["0"]["per_fact_ok"]))=="1" for r in ctrl.values()]))
        assert len({r["fed_sha256"] for r in ctrl.values()})==1 and len(ix)>0
        for w in WIDTHS:
            base=score(ctrl[w],ix)
            for a in NAMES:
                data=read((anchor if a=="momentum" else DIR)/f"{seed}-{w}-{a}.json")
                assert all(data[k]==ctrl[w][k] for k in ("fed_sha256","phase2_hash","config"))
                assert data["probes"]["0"]==ctrl[w]["probes"]["0"]
                actual=score(data,ix);delta=actual-base
                rows.append(dict(seed=seed,width=w,arm=a,questions=len(ix),base=base[0],score=actual[0],gain=delta[0],
                       end_gain=delta[1],bits_saved=-delta[2],web_delta=delta[3]))
                if a=="momentum":continue
                trace=read(DIR/f"{seed}-{w}-{a}-trace.json")
                assert len(trace)==128 and all(r["step"]==j for j,r in enumerate(trace,1))
                traces.extend(trace)
                r0=trace[0]
                checks.append(dict(seed=seed,width=w,arm=a,
                     relative_chosen=np.mean([r["chosen_norm"]/r["full_norm"] for r in trace]),
                     first_selected=r0["chosen_norm"],first_full=r0["full_norm"]))
    save("paired-results.csv",rows);save("gradient-checks.csv",checks)
    def v(w,a,k="gain"):
        return np.array([r[k] for r in rows if (r["width"],r["arm"])==(w,a)])
    def both(a):return np.mean([v(w,a) for w in WIDTHS],axis=0)
    n=len(list(DIR.glob("62??-???-*.json")))-len(list(DIR.glob("*-trace.json")))
    lines=["# 在读新文章时，只给切口后八次预测替换第一层 V 动量","","在这 8 对模型中，每次读过人工切口时，只把前八次预测的连读信号写进第一层 V 动量，平均每百道旧题多答对 0.94 道；改为后移的八次则为 −0.02 道。前八单独干预的收益相当于完整 V 动量干预收益的约六成。","",
        f"本轮在 A5000 上运行 {n} 条新的继续训练轨迹。8 对已有三层模型，宽 320/384，同为 8 个头、前馈宽 640。相同的起点、网页及顺序，每步仍计入全部 4096 次预测，每个分支读 128 步。每对只考两个模型开始时都答对的人物旧题，测验时不操作 V。每 8 步测一次，表内主指标为 17 次测验的全程梯形平均，单位为每百题多答对的道数。","",
        "|训练时哪些预测给 V 的动量提供连读梯度|宽 320 [95%]|宽 384 [95%]|两宽度平均 [95%]|","|---|---:|---:|---:|"]
    for a,label in NAMES.items():
        lines.append(f"|{label}|{ci(v(320,a))}|{ci(v(384,a))}|{ci(both(a))}|")
    near,late,rest,full=[both(a) for a in NAMES]
    lines+=["",f"事先登记的两个主对比：前八减全隔断 {ci(near,.975)} 道；前八减后移等量的八次 {ci(near-late,.975)} 道。先在种子内对两个宽度取均值，以 8 个种子为独立单位。前一对比在 {(near>0).sum()}/8 对模型中为正，后一对比在 {(near>late).sum()}/8 对中为正。",
        "",f"按上述两宽度平均的组均值，前八的增益相当于完整 V 动量增益的 {100*near.mean()/full.mean():.1f}%。另外，完整减前八为 {ci(full-near)} 道；完整减其余位置为 {ci(full-rest)} 道。轨迹会分开演化，前八和其余位置不能简单视为固定的可加份额。","",
        "|处理|末步增益，宽 320 / 384|全程正确答案损失减少，bit，宽 320 / 384|最终网页损失差，宽 320 / 384|","|---|---:|---:|---:|"]
    for a,label in NAMES.items():
        cols=[" / ".join(f"{v(w,a,k).mean():+.{p}f}" for w in WIDTHS) for k,p in (("end_gain",2),("bits_saved",4),("web_delta",5))]
        lines.append("|"+label+"|"+"|".join(cols)+"|")
    clips=[r[k] for r in traces for k in ("read_clip","cut_clip")]
    lines+=["","## 干预与核查","",
        "位置按切口后的输入位置从 1 数起，此位置负责预测下一个词。在同一个模型状态下先分别求连读候选、隔断候选的逐位置损失。连读候选只有第一层允许跨边界，另两层均隔断。选定目标的梯度以全批损失的原分母加总，使用对应候选原生的全局梯度裁剪因子。隔断的当步权重和其他参数状态保留，只将选定目标的连读减隔断梯度差写入 V 的 Muon 动量；这个差会影响之后的权重更新。每个分支接下来按自身状态继续训练。",
        "",f"原有全隔断和全 V 动量分支的首对重放，最大全程分数偏差为 {max(abs(r['error']) for r in audit['checks']):.3f} 道。正式分析使用{'本轮重跑' if audit['replay_all'] else '历史同源'}的配对参照。各条件的起点旧题结果和训练输入、目标哈希均核对一致。",
        "",f"共 {len(traces)} 个干预步，每 32 步核查一次选定位置与其余位置的独立梯度和，最大相对误差 {max(r['split_err'] for r in traces):.2e}。裁剪系数重建的最大相对误差 {max(r['clip_err'] for r in traces):.2e}；由梯度重建实际全 V 动量差的最大相对误差 {max(r['full_err'] for r in traces):.2e}。候选出现裁剪的比例 {100*np.mean(np.asarray(clips)<1):.3f}%（{sum(v<1 for v in clips)}/{len(clips)}），两候选裁剪因子的平均绝对差 {np.mean([abs(r['read_clip']-r['cut_clip']) for r in traces]):.6f}。",
        "", "这里测试人工中点、512 位置片段、128 窗口、指定 Muon 学习率的小模型。结果只衡量 V 动量这条路径，仍有其他参数的更新也可影响遗忘。",
        "", "[预登记](PLAN.md) · [逐种子成绩](paired-results.csv) · [梯度核查](gradient-checks.csv)"]
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    main()
