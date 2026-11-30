import argparse
from stats import data_for, delta, eq, mean, OUT, show, stats, write_csv
import json

p=argparse.ArgumentParser();p.add_argument("--k",type=int,required=True);k=p.parse_args().k
near=f"allnear-{k}";far=f"allfar-{k}"
arms=("split-none","continuous-none",near,far)
data,rows,docs=data_for("confirmation",arms)
for seed in range(611,619):
    for arm,route in ((near,"near"),(far,"far")):
        r=json.loads((OUT/f"confirmation/{arm}/{seed}.json").read_text())
        assert (r["route"],r["boundary_k"],r["omit"])==(route,k,"none")
write_csv(OUT/f"full-targets/arms-{k}.csv",rows)
base=delta(data,"continuous-none","split-none")
a=delta(data,"continuous-none",near);b=delta(data,far,"split-none")
flags=dict(width=k,positive=stats(base)[1]>0,near_equivalent=eq(a),far_equivalent=eq(b))
flags["both_directions"]=all(flags[key] for key in ("positive","near_equivalent","far_equivalent"))
lines=[f"所有 512 个目标均计入训练；确认组独立模型和读物；K={k}。",
       "条件　全程平均保留率　终点保留率　正确答案比特增量"]
for arm in arms:
    lines.append(arm+"　"+"　".join(f"{mean(v[i] for v in data[arm]):.3f}" for i in (0,1,2)))
lines.append("连续减隔断，全程，95%　"+show(base))
for label,l,r in (("连续减近端","continuous-none",near),("远端减隔断",far,"split-none")):
    for metric,name in ((0,"全程（百分点）"),(1,"终点（百分点）"),(2,"全程答案比特")):
        lines.append(f"{label}　{name}　90%　"+show(delta(data,l,r,metric),.90))
lines.append(str(flags))
(OUT/f"full-targets/decision-{k}.json").write_text(json.dumps(flags,indent=2))
(OUT/f"full-targets/RESULTS-{k}.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
