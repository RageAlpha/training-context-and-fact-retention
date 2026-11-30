"""Paired natural V-momentum arms on unused FineWeb documents and fresh fact models."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
MOVED = HERE.parents[1] / "moved-cut"
sys.path.insert(0, str(MOVED / "independent"))
import run_independent as prior
from design import output_csv, read

engine = prior.engine
TOP = prior.TOP
POOL = HERE / "reading-corpus"
SEEDS = (*range(8401, 8409), *range(8501, 8509))


def prepare():
    sys.path.insert(0, str(TOP / "prep-deps"))
    import pyarrow.parquet as pq
    source = TOP.parents[1] / "families/llm/testbed-facts-v1/data/fineweb_edu/shard_00000.parquet"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "6a3450ea745ee6b6830c09819c0f2c72682eba443022de595bcb50ceb3092c22"
    POOL.mkdir(exist_ok=True)
    if not (POOL / "provenance.json").exists():
        table = pq.read_table(source, columns=["text"]).column("text")
        seen = set()
        docs = []
        for i, record in enumerate(table):
            value = record.as_py()
            key = hashlib.sha256(value.encode()).hexdigest()
            if i >= 36512 and key not in seen:
                docs.append((i, key, value))
            seen.add(key)
        tok = Tokenizer.from_file(str(prior.POOL / "tokenizer.json"))
        rows = []
        with (POOL / "train.bin").open("wb") as f:
            for begin in range(0, len(docs), 128):
                group = docs[begin:begin+128]
                batches = tok.encode_batch([d[2] for d in group])
                for (i, key, _), seq in zip(group, batches):
                    assert 0 not in seq.ids
                    rows.append(dict(source_row=i, sha256=key, offset=f.tell()//2, tokens=len(seq.ids)))
                    f.write(np.asarray([0, *seq.ids], dtype=np.uint16).tobytes())
        output_csv(POOL / "documents.csv", rows)
        for name in ("tokenizer.json", "val.bin"):
            path = POOL / name
            if not path.exists():
                path.symlink_to((prior.POOL / name).resolve())
        metadata = read(prior.POOL / "meta.json")
        tokens = (POOL / "train.bin").stat().st_size // 2
        nbytes = sum(len(d[2].encode()) for d in docs)
        metadata["train"] = dict(tokens=tokens, utf8_bytes=nbytes, bytes_per_token=nbytes/tokens, docs=len(rows))
        engine.setup.dump(POOL / "meta.json", metadata)
        engine.setup.dump(POOL / "provenance.json", dict(first=36512, stop=len(table), unique=len(rows),
                           train_sha256=hashlib.sha256((POOL / "train.bin").read_bytes()).hexdigest()))
    with (POOL / "documents.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["tokens"]) >= 513]
    rng = np.random.default_rng(84018501)
    groups = np.array_split(rng.permutation(len(rows)), len(SEEDS))
    manifest = []
    used = set()
    for seed, group in zip(SEEDS, groups):
        docs = [rows[i] for i in rng.choice(group, size=1024, replace=True)]
        keys = {d["sha256"] for d in docs}
        assert keys.isdisjoint(used)
        used.update(keys)
        starts = np.array([rng.integers(int(d["offset"])+1, int(d["offset"])+int(d["tokens"])-511) for d in docs]).reshape(128, 8)
        path = HERE / f"starts-{seed-1100}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path), starts)
        else:
            np.save(path, starts)
        manifest.append(dict(seed=seed, docs=len(keys), schedule=hashlib.sha256(path.read_bytes()).hexdigest()))
    if (HERE / "schedules.csv").exists():
        with (HERE / "schedules.csv").open() as f:
            assert list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in manifest]
    else:
        output_csv(HERE / "schedules.csv", manifest)


def configure():
    engine.CONTROL = engine.ps.DIR = HERE
    engine.ps.POOL = POOL
    engine.name = lambda seed, width, cut, d: HERE / "runs" / f"{seed}-{width}-b{cut}-d{d}.json"
    engine.expected.cache_clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    freeze = engine.setup.job.freeze
    stamp = max(freeze(HERE / n) for n in ("PLAN.md", "replicate_v2.py"))
    prepare()
    stamp = max(stamp, freeze(HERE / "schedules.csv"), freeze(POOL / "provenance.json"))
    if args.prepare:
        return
    geo = TOP / "v-update-geometry"
    sys.path.insert(0, str(geo))
    acquire = runpy.run_path(str(geo / "arch.py"))["trunk"]
    acquire.__globals__["DIR"] = HERE
    configure()
    for seed in SEEDS:
        cut = 320 if seed < 8500 else 192
        reference = acquire(320, seed)
        assert reference["config"]["fseed"] == reference["config"]["seed"] == seed
        for offset in (-1, 0, 8, 64):
            engine.run(seed, 320, cut, offset, 128, stamp)
        print(seed, "four long trajectories verified", flush=True)


if __name__ == "__main__":
    main()
