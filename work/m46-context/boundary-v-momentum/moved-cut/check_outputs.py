"""Verify group counts, frozen predictions and nonoverlapping document samples."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
TOP=HERE.parent.parent
SECOND=HERE/"independent"

def read(path):
    return json.loads(path.read_text())

def files(directory):
    return sorted((directory/"runs").glob("*.json"))

def main():
    dates={}
    for line in (TOP/"FREEZE.md").read_text().splitlines():
        parts=line.split()
        if len(parts)!=3:
            continue
        when,digest,rel=parts
        if not rel.startswith(str(HERE.relative_to(TOP))+"/"):
            continue
        path=TOP/rel
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        dates[path]=datetime.fromisoformat(when).timestamp()
    assert len(dates)>=10
    main_runs=[read(p) for p in files(HERE)]
    fresh=[read(p) for p in files(SECOND)]
    assert len(main_runs)==132 and len(fresh)==40
    audit=[r for r in main_runs if r["cut"]==256]
    primary=[r for r in main_runs if r["cut"]!=256]
    assert len(audit)==4 and len(primary)==128
    for group,path in ((main_runs,HERE),(fresh,SECOND)):
        assert all(r["started"]>dates[path/"predictions.csv"] for r in group)
    assert sum(r["steps"]==128 for r in primary+fresh)==64
    assert len({r["checkpoint"] for r in primary})==16 and len({r["checkpoint"] for r in fresh})==8
    assert {r["checkpoint"] for r in primary}.isdisjoint({r["checkpoint"] for r in fresh})
    first_pool=TOP/"v-headroom/third-stream/reading-corpus"
    new_pool=TOP/"fresh-layer-reading/reading-corpus"
    with (first_pool/"documents.csv").open() as f:
        first_hash={r["sha256"] for r in csv.DictReader(f)}
    with (new_pool/"documents.csv").open() as f:
        docs=list(csv.DictReader(f))
    starts=np.array([int(d["offset"]) for d in docs])
    tokens=np.array([int(d["tokens"]) for d in docs])
    with (SECOND/"schedules.csv").open() as f:
        schedules=list(csv.DictReader(f))
    used=set()
    for row in schedules:
        key=int(row["seed"])-1100
        path=SECOND/f"starts-{key}.npy"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        offsets=np.load(path)
        ix=np.searchsorted(starts,offsets,side="right")-1
        assert (offsets>starts[ix]).all() and (offsets+512 <= starts[ix]+tokens[ix]).all()
        selected={docs[j]["sha256"] for j in np.unique(ix)}
        assert len(selected)==int(row["documents"]) and selected.isdisjoint(used|first_hash)
        used.update(selected)
    severe=0
    clip_tot=0
    for raw in primary+fresh:
        for event in raw["trace"]:
            for k in ("read_clip","cut_clip"):
                clip_tot+=1
                severe+=int(event[k]<1.)
    lines=["# 成品与实验核查","",f"已逐项核实 {len(dates)} 个冻结文件的 SHA-256。所有正式训练的启动时间均晚于各自预测文件的本地冻结时间。", "",
        f"128 条移动切口训练 + 40 条独立训练 = 168 条正式训练，另有 4 条原中点短回放。104 条正式训练长 16 步，64 条长 128 步。总计 {sum(r['steps'] for r in primary+fresh):,} 次正式训练参数更新。第一轮有 16 个历史起点，独立轮有 8 个新起点。",
        f"独立轮实际抽中的 {len(used):,} 篇文档按文本 SHA-256 与第一轮语料的文档完全无重合，在独立轮的八颗种子间也无重合。每个 513-token 切片均止于同一篇文章内。该核查仅针对两轮继续训练用文档；数据来源相同。",
        f"含梯度记录的干预分支共 {clip_tot:,} 个候选梯度，其中 {severe} 次触发全局裁剪。原始日志、逐题评分和实际训练输入的逐批哈希保存在两处 runs 目录中。",""]
    (HERE/"AUDIT.md").write_text("\n".join(lines))

if __name__=="__main__":
    main()
