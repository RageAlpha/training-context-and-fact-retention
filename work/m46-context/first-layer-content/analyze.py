from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent
LABEL={"fixed":"固定乱序词串","constant":"固定词频平均表示","restore":"恢复本段强度并保留前文信息","split":"中点隔断","self":"原文","foreign":"他篇前文","empty":"全空前文槽位","scale":"仅按位置缩小输出","forward":"仅前向缩小","backward":"仅反向缩小","keys":"原文键、前文值归零","foreignkeys":"他篇键、原文值","foreignvalues":"原文键、他篇值","earlyscale":"只缩小前八个位置","latescale":"只缩小第九个起的位置"}
PAIRS=[("fixed","split"),("self","fixed"),("constant","split"),("self","constant"),("constant","empty"),("self","restore"),("restore","split"),("restore","keys"),("self","split"),("self","foreign"),("foreign","split"),("empty","split"),("self","empty"),("scale","split"),("self","scale"),("forward","split"),("backward","split"),("forward","backward"),("forward","scale"),("backward","scale"),("keys","split"),("self","keys"),("keys","empty"),("self","foreignvalues"),("self","foreignkeys"),("earlyscale","split"),("latescale","split"),("earlyscale","scale")]
def interval(x,level):
    mean=x.mean()
    radius=t.ppf((1+level)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return (mean,mean-radius,mean+radius)

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    results=[]; contrasts=[]
    report=["# 第一层跨中点读取的内容与训练信号","", "单位为每百道起点会答的旧题，阅读全程 17 个测量点按梯形规则平均。每组八个训练种子等权，同一种子各条件起点和网页输入、目标相同。网页验证损失越小越好。条件差的区间按种子配对。除原文与他篇事先约定的等效检验外，其余对比为机制探索，区间未校正多重比较。"]
    for first in (3901,1901):
        seeds=list(range(first,first+8))
        modes=[m for m in (["split"]+[k for k in LABEL if k!="split"]) if all((OUT/str(s)/f"{m}.json").exists() for s in seeds)]
        if not modes:continue
        report+=["",f"## 模型起点 {first}–{seeds[-1]}","","|读法|平均旧题成绩|相对隔断增益|网页验证损失|","|---|---:|---:|---:|"]
        values={};web={};previous={}
        for m in modes:
            data=[json.loads((OUT/str(s)/f"{m}.json").read_text()) for s in seeds]
            v=[];wl=[]
            for s,r in zip(seeds,data):
                p=r["probes"];ix=[i for i,c in enumerate(p["0"]["per_fact_ok"]) if c=="1"]
                nums=[sum(p[str(j)]["per_fact_ok"][i]=="1" for i in ix) for j in range(0,129,8)]
                score=100*(sum(nums)-(nums[0]+nums[-1])/2)/(16*len(ix))
                np.testing.assert_allclose(score,r["retention"],atol=1e-10,rtol=0)
                assert r["calls"]==[128]*3 and r["mode"]==m and len(r["shifts"])==128
                signature=(r["phase2_hash"],r["fed_sha256"],r["probes"]["0"]["per_fact_ok"],r["config"]["gckpt"])
                assert previous.setdefault(s,signature)==signature
                v.append(score);wl.append(r["val_loss"])
                bits=np.array([[p[str(j)]["per_fact_bits"][i] for i in ix] for j in range(0,129,8)]).mean(axis=1)
                mean_bits=(bits.sum()-(bits[0]+bits[-1])/2)/16
                results.append(dict(seed=s,mode=m,retention=score,web_loss=r["val_loss"],initial_correct=len(ix),
                                    answer_bits_auc=mean_bits,answer_bits_at_8=bits[1],answer_bits_at_end=bits[-1],
                                    still_correct_at_8=100*nums[1]/len(ix),still_correct_at_end=100*nums[-1]/len(ix)))
            values[m]=np.array(v);web[m]=np.array(wl)
            report.append(f"|{LABEL[m]}|{np.mean(v):.2f}|{np.mean(values[m]-values['split']):+.2f}|{np.mean(wl):.4f}|")
        report+=["","|条件差|均值|95% 区间|90% 区间|正值种子|","|---|---:|---:|---:|---:|"]
        for a,b in PAIRS:
            if a not in values or b not in values:continue
            x=values[a]-values[b]
            mean,l,h=interval(x,.95);_,l9,h9=interval(x,.90)
            report.append(f"|{LABEL[a]} 减 {LABEL[b]}|{mean:+.2f}|[{l:+.2f}, {h:+.2f}]|[{l9:+.2f}, {h9:+.2f}]|{sum(x>0)}/8|")
            contrasts.append(dict(first=first,a=a,b=b,mean=mean,lo95=l,hi95=h,lo90=l9,hi90=h9,web_loss_difference=(web[a]-web[b]).mean()))
        if {"self","keys","restore","split"}<=values.keys():
            interaction=values["self"]-values["keys"]-values["restore"]+values["split"]
            m,l,h=interval(interaction,.95)
            report+=["",f"两种干预的交互作用为 {m:+.2f} 道，95% 配对区间 [{l:+.2f}, {h:+.2f}]。计算为原文减去仅缩小本段、再减去仅加入前文信号、加回隔断。"]
    if results:
        save("branches.csv",results);save("contrasts.csv",contrasts)
        (OUT/"RESULTS.md").write_text("\n".join(report)+"\n")
        print("\n".join(report))
if __name__=="__main__":main()
