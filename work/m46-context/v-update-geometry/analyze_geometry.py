"""Build run-level and seed-level tables from the frozen interventions."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

DIR=Path(__file__).resolve().parent
SOURCE=DIR.parent/"v-headroom/third-stream"
CASES=json.loads((SOURCE/"weights.json").read_text())
SEEDS=[c["seed"] for c in CASES]
WIDTHS=(320,384)
ARMS=("control","natural","matched","scrambled","momentum")

def read(path):
    return json.loads(path.read_text())

def csv_out(file,rows):
    with (DIR/file).open("w") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def interval(x,level=.95,places=2):
    x=np.asarray(x,dtype=float)
    assert np.isfinite(x).all()
    m=x.mean()
    h=t.ppf((1+level)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return f"{m:+.{places}f} [{m-h:+.{places}f}, {m+h:+.{places}f}]"

def accuracy(raw,ids,z):
    m=np.array([raw["margins"][str(i)] for i in range(0,129,8)])[:,ids]
    score=100*((m>0)@z)
    return (score[1:]+score[:-1]).mean()/2

def flips(first,second):
    return sum(sum(a!=b for a,b in zip(x["per_fact_ok"],second["probes"][k]["per_fact_ok"])) for k,x in first["probes"].items())

def main():
    runs,geoms,local,all_probes=[],[],[],[]
    for c in CASES:
        s=c["seed"]
        z=np.asarray(c["weights"]);z=z/z.sum()
        by_width={}
        for w in WIDTHS:
            d=int(w==320)
            ref=read(SOURCE/f"w{w}-s{s}-d{d}-none.json")
            data={a:read(DIR/f"{s}-{w}-{a}.json") for a in ARMS}
            other=read(DIR/"readout"/f"{s}-{w}.json")
            control=data["control"]
            for raw in [*data.values(),other]:
                assert all(raw[k]==ref[k] for k in ("config","fed_sha256","phase2_hash"))
                assert raw["probes"]["0"]==ref["probes"]["0"]
            scores={a:accuracy(r,c["ids"],z) for a,r in data.items()}
            for a,r in data.items():
                runs.append(dict(seed=s,width=w,arm=a,score=scores[a],gain=scores[a]-scores["control"],web_delta=r["val_loss"]-control["val_loss"]))
            trace=read(DIR/f"{s}-{w}-control-trace.json")
            p=[r["probe"] for r in trace if "probe" in r]
            q=[r["probe"] for r in read(DIR/"readout"/f"{s}-{w}-trace.json")]
            for item,step in zip(p,range(16,129,16)):
                expected=-np.array(control["probes"][str(step)]["per_fact_bits"])[c["ids"]]@z
                assert abs(expected-item["score"])<.006
            a={arm:read(DIR/f"{s}-{w}-{arm}-trace.json") for arm in ("matched","scrambled")}
            verify_actual=np.array([r.get("achieved",0) for r in a["matched"]])
            np.testing.assert_allclose(verify_actual,[r.get("achieved",0) for r in a["scrambled"]],rtol=4e-6)
            geoms.append(dict(seed=s,width=w,natural_relative=np.mean([r["relative"] for r in trace[1:]]),
                matched_relative=verify_actual[1:].mean(),
                local_bit=np.mean([i["half"] for i in p]),sensitivity=np.mean([i["sensitivity"] for i in p]),
                cos=np.mean([i["cos"] for i in p]),FD_max_abs=max(abs(i["half"]-i["slope"]) for i in p),
                old_control_error=scores["control"]-accuracy(ref,c["ids"],z),
                native_error=scores["natural"]-scores["momentum"],control_flips=flips(control,ref),
                native_flips=flips(data["natural"],data["momentum"]),readout_error=accuracy(other,c["ids"],z)-scores["control"],
                activation_relative=np.mean([j["relative"] for j in q]),matched_activation_bit=np.mean([j["matched"] for j in q]),
                local_replay_max_abs=max(abs(j["direct"]-j["replay"]) for j in q)))
            by_width[w]=(p,q,verify_actual)
        p1,q1,a1=by_width[320];p2,q2,a2=by_width[384]
        np.testing.assert_allclose(a1,a2,rtol=4e-6)
        for j,(a,b,c1,c2) in enumerate(zip(p1,p2,q1,q2)):
            weights=np.array(c1["token_weight"])
            np.testing.assert_array_equal(weights,c2["token_weight"])
            np.testing.assert_array_equal(c1["token_ids"],c2["token_ids"])
            ua,ub=np.array(c1["odds"]),np.array(c2["odds"])
            ca,cb=np.array(c1["slope"]),np.array(c2["slope"])
            prob_factor=(ca-cb)*(ua+ub)/2 @ weights
            odds_factor=(ca+cb)*(ua-ub)/2 @ weights
            diff=c1["direct"]-c2["direct"]
            assert abs(prob_factor+odds_factor-diff)<1e-8
            sens=.001*(a["sensitivity"]-b["sensitivity"])*(a["cos"]+b["cos"])/2
            cos=.001*(a["sensitivity"]+b["sensitivity"])*(a["cos"]-b["cos"])/2
            assert abs(sens+cos-(a["slope"]-b["slope"]))<1e-9
            r1,r2=c1["relative"],c2["relative"]
            eff1,eff2=c1["direct"]/r1,c2["direct"]/r2
            all_probes.append(dict(seed=s,step=(j+1)*16,grad_response=sens,grad_direction=cos,
                direct_gap=diff,confidence=prob_factor,odds=odds_factor,
                generated_size=(r1-r2)*(eff1+eff2)/2,downstream_response=(eff1-eff2)*(r1+r2)/2,
                matched_activation=c1["matched"]-c2["matched"]))
        local.append(dict(seed=s,**{k:np.mean([r[k] for r in all_probes[-8:]]) for k in list(all_probes[-1])[2:]}))
    csv_out("runs.csv",runs);csv_out("widths.csv",geoms);csv_out("probes.csv",all_probes);csv_out("paired-local.csv",local)
    def vals(rows,key,**filters):
        return np.array([r[key] for r in rows if all(r[k]==v for k,v in filters.items())])
    def gain(w,a):return vals(runs,"gain",width=w,arm=a)
    def geom(w,k):return vals(geoms,k,width=w)
    gap=gain(320,"matched")-gain(384,"matched")
    direction=np.mean([gain(w,"matched")-gain(w,"scrambled") for w in WIDTHS],axis=0)
    lines=["# 第一层 V 的更新怎样影响旧题","",
        "A5000 实跑 12 对小模型。模型来自已有研究，本轮使用第三套 FineWeb 文章和事先选定的人物题及题权。每个种子、宽度有 5 条主要轨迹和 1 条读出诊断轨迹，共 144 条，每条继续训练 128 步。同一对模型读完全相同的 token。宽 320 和 384 分别有 10 和 12 个头，每头 32 维，前馈宽度也随模型宽度增加。宽 320 在开始时多一次旧题复习，延续前一轮配平。","","## 每百道旧题，全程平均多答对几道","",
        "相对同一起点隔断分支。先在每个种子内对 17 次测验按梯形法求平均，再汇总配对种子。表内单列区间为 95%。","","|干预|宽 320|宽 384|320 减 384|","|---|---:|---:|---:|"]
    for a,label in (("natural","自然的 V 动量更新"),("matched","每步改动相同比例，保留方向"),("scrambled","每步改动相同比例，打乱方向")):
        x,y=[gain(w,a) for w in WIDTHS]
        lines.append(f"|{label}|{interval(x)}|{interval(y)}|{interval(x-y)}|")
    lines+=["",f"预设主比较的同时校正区间：等幅后两宽度差 {interval(gap,.975)} 道；同幅原方向减打乱方向（两宽度平均）{interval(direction,.975)} 道。两个对比均按种子配对，分别用 97.5% 区间。",
        "", "大小以 V 矩阵的 Frobenius 范数为分母，每个种子逐步取两个隔断模型自然幅度的几何平均。首步没有先前历史，两组均为零。打乱用全程固定的行列符号翻转，保留当步矩阵全部奇异值。各训练分支会按自己的新状态继续学习。"]
    for w in WIDTHS:
        lines.append(f"\n宽 {w} 的自然修正平均为 V 长度的 {100*geom(w,'natural_relative').mean():.4f}%，匹配后为 {100*geom(w,'matched_relative').mean():.4f}%。")
    lines+=["","## 答旧题时，等幅改变 V 的即时影响","",
        "沿隔断轨迹，每 16 步临时对第一层 V 施加正、负千分之一的相对位移，测完恢复。局部收益是正确答案 log₂ 概率的中心差分，单位 bit。它与全程答对题数是两个独立测量。","","|指标|宽 320|宽 384|","|---|---:|---:|"]
    for k,label,n in (("local_bit","同幅 V 位移对正确答案的影响，bit",5),("sensitivity","沿最有利方向的局部敏感度（每单位相对位移）",2),("cos","自然更新与最有利方向的余弦",5),("activation_relative","第一层注意力输出的相对位移",6),("matched_activation_bit","直接令注意力输出移动千分之一，bit",5)):
        lines.append(f"|{label}|{interval(geom(320,k),places=n)}|{interval(geom(384,k),places=n)}|")
    lines+=["", "按每个种子、时间点先分解再平均；各分解内两项之和重建对应直接效应差。确认子集不含提出读出实验时已看过的第 1 对。下表给出各项的描述性 95% 配对区间。","",
            "|宽 320 减 384 的局部效应，bit|全部 12 对|后续 11 对|","|---|---:|---:|"]
    for key,label in (("direct_gap","同幅 V 的总效应差"),("grad_response","V 梯度长度与参数尺度"),("grad_direction","梯度与更新方向的对齐"),("confidence","正确词原有置信度的贡献"),("odds","正确词相对其他词的推动幅度贡献"),("generated_size","第一层注意力输出位移大小的贡献"),("downstream_response","沿实际输出方向的后续响应贡献"),("matched_activation","直接等幅干预注意力输出后的效应差")):
        v=vals(local,key)
        lines.append(f"|{label}|{interval(v,places=5)}|{interval(v[1:],places=5)}|")
    lines+=["",f"读出实验预设的两个确认性比较（后 11 对，97.5%）：直接等幅干预第一层注意力输出后差 {interval(vals(local,'matched_activation')[1:],.975,5)} bit；正确词 log odds 位移的贡献 {interval(vals(local,'odds')[1:],.975,5)} bit。",
    "", "正确词 log odds 衡量正确词和全部其他词的相对优势。把答案当前的置信度和受到的推动逐词配对作对称替换，可把概率的改变量拆成两项。第一层注意力输出是在输出投影之后、进入残差之前测量；按题权聚合全部有效输入位置的平方和。后续响应包含信号方向与模型剩余部分对该方向的反应。各分解是同一局部效应的不同观察角度，不能跨组相加。","","## 审核与范围",""]
    for key,fl,label in (("old_control_error","control_flips","隔断与既有原生隔断"),("native_error","native_flips","影子算法与本轮原生动量实现")):
        err=np.abs(vals(geoms,key))
        lines.append(f"{label}：24 个模型加权全程分数的平均绝对偏差 {err.mean():.4f} 道，最大 {err.max():.4f} 道；所有旧题测验合计 {sum(vals(geoms,fl))} 个判定不同。预设平均绝对偏差 0.25 道门槛{'通过' if err.mean()<.25 else '未通过'}。\n")
    lines+= [f"梯度预测与实测中心差分的最大差 {max(vals(geoms,'FD_max_abs')):.6f} bit；直接注入第一层注意力输出与实际修改 V 的最大差 {max(vals(geoms,'local_replay_max_abs')):.6f} bit。读出重放隔断与主轮隔断平均绝对差 {np.abs(vals(geoms,'readout_error')).mean():.4f} 道。",
        "", "宽度关联包含注意力头数、前馈层宽度和学习历史。在这个模型家族中可以直接干预更新方向和幅度。局部概率分解并不能将全程中每一道旧题的得失逐一归因，也未检验更大模型或其他优化器。",
        "", "[预登记](PLAN.md) · [重放审核补充](REPLAY.md) · [读出实验登记](READOUT-PLAN.md) · [逐轨迹结果](runs.csv) · [逐种子局部分解](paired-local.csv)"]
    (DIR/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":
    main()
