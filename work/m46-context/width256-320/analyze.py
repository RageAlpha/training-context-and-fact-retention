"""Audit four model sizes against the same input tokens and compare paired branches."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
TOPIC = OUT.parent
sys.path.insert(0, str(TOPIC / "width384-first4"))
from analyze import ARMS, SEEDS, TIMES, file_for, metrics, read, stats, write_csv

WIDTHS = (192, 256, 320, 384)
ORIGINAL = TOPIC / "residual-positions"
TRUNKS = {192: ORIGINAL, 256: OUT/"256", 320: OUT/"320", 384: TOPIC/"width384-first4"}

def source(width, arm, seed):
    if width in (192, 384):
        return file_for(str(width), arm, seed)
    return OUT / str(width) / "runs" / arm / f"{seed}.json"

def token_hashes(corpus, seed):
    starts = np.load(ORIGINAL / f"starts/{seed}.npy")
    assert starts.shape == (128, 8)
    chunk_hash, feed_hash = hashlib.sha256(), hashlib.sha256()
    for start in starts:
        tokens = corpus[start[:, None] + np.arange(513)].astype(np.int64)
        assert not (tokens == 0).any()
        chunk_hash.update(tokens.tobytes())
        feed_hash.update(tokens[:, :-1].tobytes())
        feed_hash.update(tokens[:, 1:].tobytes())
    return chunk_hash.hexdigest(), feed_hash.hexdigest()

def collect():
    corpus = np.memmap(TOPIC/"segment-length-512/engine/data/fineweb_v1024/train.bin", mode="r", dtype=np.uint16)
    rows = []
    for seed in SEEDS:
        chunk_hash, feed_hash = token_hashes(corpus, seed)
        trunks = {w:read(TRUNKS[w]/f"trunks/{seed}.json") for w in WIDTHS}
        before = {w:t["probes"]["0"] for w,t in trunks.items()}
        learned = {w:{i for i, v in enumerate(p["per_fact_ok"]) if v == "1"} for w,p in before.items()}
        common = set.intersection(*learned.values())
        assert common
        for width in WIDTHS:
            trunk = trunks[width]
            cfg = trunk["config"]
            checkpoint = TRUNKS[width] / f"trunks/{seed}.pt"
            assert checkpoint.is_file()
            assert cfg == dict(trunks[192]["config"], d_model=width, n_heads=width//32,
                               dense_hidden=width*2, gckpt=str(checkpoint))
            assert cfg["seed"] == cfg["fseed"] == seed and cfg["lr"]*cfg["glrx"] == .001
            assert trunk["phase2_hash"] == trunks[192]["phase2_hash"] and trunk["window"] == 128
            for arm in ARMS:
                path = source(width, arm, seed)
                branch = read(path)
                assert branch["config"] == cfg and branch["params"] == trunk["params"]
                assert branch["probes"]["0"] == before[width]
                assert set(branch["probes"]) == set(map(str,TIMES))
                assert all(len(p["per_fact_ok"]) == 320 and set(p["per_fact_ok"]) <= {"0","1"}
                           for p in branch["probes"].values())
                assert (branch["phase2_hash"], branch["fed_sha256"]) == (chunk_hash, feed_hash)
                assert (branch["window"],branch["training_span"],branch["training_rows"],branch["omit"]) == (128,512,8,"none")
                assert branch["midpoint_cut"] == (arm != "continuous-none")
                assert branch["prefix_mode"] == ("continuous" if arm == "continuous-none" else "split")
                assert branch["route"] == ("near" if arm == "allnear-4" else "plain")
                assert arm != "allnear-4" or branch["boundary_k"] == 4
                for scope, ids in (("own", learned[width]), ("common", common)):
                    rows.append(dict(width=width, seed=seed, arm=arm, scope=scope, learned=len(ids),
                                     params=branch["params"], source=str(path.relative_to(TOPIC)),
                                     feed_sha256=feed_hash, **metrics(branch["probes"], sorted(ids))))
    return rows

def summarize(rows):
    scores = {(r["width"],r["seed"],r["arm"],r["scope"]):r["auc"] for r in rows}
    assert len(scores) == len(rows) == 192
    historical = TOPIC / "width384-first4/arm-results.csv"
    for r in csv.DictReader(historical.open()):
        if r["scope"] == "自身":
            np.testing.assert_allclose(scores[int(r["size"]),int(r["seed"]),r["arm"],"own"], float(r["auc"]), atol=1e-10, rtol=0)
    comparisons = []
    summary = []
    lines = ["# 人物旧题保留率，四档模型宽度","",
             "每个宽度有 8 个种子。每个数字表示继续读新文章期间，起点答对的旧题平均每 100 道还能答对几道。先按训练过程算平均，再对 8 个种子等权平均。区间按 8 个随机种子的配对差计算，是各比较单独的 95% t 区间。",""]
    for scope, label in (("own","按各模型自己起初会的旧题"),("common","只比较同一种子下四档模型起初都会的旧题")):
        lines.extend([f"## {label}", "", "| 宽度 | 中间隔断 | 只让前 4 个位置回看 | 一直能回看 | 前 4 个相比隔断的增益 [95% 区间] | 一直回看相比隔断的增益 [95% 区间] |",
                      "|---:|---:|---:|---:|---:|---:|"])
        for width in WIDTHS:
            group = [r for r in rows if r["width"] == width and r["scope"] == scope]
            arm_means = [mean(r["auc"] for r in group if r["arm"] == a) for a in ARMS]
            intervals = []
            for left,right in ((ARMS[1],ARMS[0]),(ARMS[2],ARMS[0]),(ARMS[2],ARMS[1])):
                differences = [scores[width,s,left,scope]-scores[width,s,right,scope] for s in SEEDS]
                midpoint, low, high = stats(differences)
                summary.append(dict(width=width, scope=scope, left=left, right=right, mean=midpoint,
                                    ci95_low=low, ci95_high=high, positive=sum(x>0 for x in differences)))
                intervals.append(f"{midpoint:+.2f} [{low:.2f}, {high:.2f}]")
                for s, diff in zip(SEEDS,differences):
                    comparisons.append(dict(width=width,seed=s,scope=scope,left=left,right=right,gain=diff))
            lines.append("| " + " | ".join([str(width),*(f"{x:.2f}" for x in arm_means),*intervals[:2]]) + " |")
        lines.append("")
    lines.extend(["宽度 256 和 320 共新增 16 个学完事实的起点、48 条继续训练分支。宽度 192 和 384 复用既有 48 条分支。对全部 96 条逐项核对模型配置、起点测试、训练用输入与目标词元、顺序和 17 个测试时刻；两档历史结果与原评分一致。","",
                  "固定 3 层、学习率 0.001、每层窗口 128、每步 4096 个目标、128 步。各宽度的主结果使用各自起点答对的题目。共同题目对照进一步固定题目身份。四个宽度均属于建模数据。"])
    write_csv(OUT/"branches.csv", rows)
    write_csv(OUT/"paired.csv",comparisons)
    write_csv(OUT/"contrasts.csv",summary)
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__ == "__main__":
    summarize(collect())
