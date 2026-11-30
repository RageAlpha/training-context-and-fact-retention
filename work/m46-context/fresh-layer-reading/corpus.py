"""Prepare a disjoint continuation pool from the unused suffix of the same raw shard."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
POOL=OUT/"reading-corpus"
REPO=OUT.parents[2]
SOURCE=REPO/"families/llm/testbed-facts-v1/data/fineweb_edu/shard_00000.parquet"
ORIGINAL=SOURCE.parents[1]/"fineweb_v1024"

def prepare():
    from tokenizers import Tokenizer
    sys.path.insert(0,str(OUT.parent/"prep-deps"))
    import pyarrow.parquet as pq
    POOL.mkdir(exist_ok=True)
    source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert source_hash=="6a3450ea745ee6b6830c09819c0f2c72682eba443022de595bcb50ceb3092c22"
    texts=pq.read_table(SOURCE,columns=["text"]).column("text")
    tok=Tokenizer.from_file(str(ORIGINAL/"tokenizer.json"))
    assert tok.token_to_id("<|endoftext|>")==0
    seen=set(); docs=[]; old_hashes=set()
    for i in range(24512):
        text=texts[i].as_py()
        digest=hashlib.sha256(text.encode()).hexdigest()
        if i<12512:
            old_hashes.add(digest)
        elif digest not in old_hashes and digest not in seen:
            seen.add(digest);docs.append((i,digest,text))
    assert not seen & old_hashes and len(docs)>11500
    with (POOL/"train.bin").open("wb") as f,(POOL/"documents.csv").open("w",newline="") as manifest:
        writer=csv.writer(manifest);writer.writerow(["source_row","sha256","offset","tokens"])
        for j in range(0,len(docs),256):
            group=docs[j:j+256]
            for (idx,digest,_),encoded in zip(group,tok.encode_batch([d[2] for d in group])):
                assert 0 not in encoded.ids
                arr=np.array([0,*encoded.ids],dtype=np.uint16)
                writer.writerow([idx,digest,f.tell()//2,len(arr)-1]);f.write(arr.tobytes())
    for name in ("tokenizer.json","val.bin"):
        (POOL/name).symlink_to(ORIGINAL/name)
    meta=json.loads((ORIGINAL/"meta.json").read_text())
    tokens=(POOL/"train.bin").stat().st_size//2
    size=sum(len(text.encode("utf-8")) for _,_,text in docs)
    meta["train"]=dict(tokens=tokens,utf8_bytes=size,bytes_per_token=size/tokens,docs=len(docs))
    (POOL/"meta.json").write_text(json.dumps(meta,indent=2))
    (POOL/"provenance.json").write_text(json.dumps(dict(source=str(SOURCE),source_sha256=source_hash,first=12512,stop=24512,distinct=len(docs),train_sha256=hashlib.sha256((POOL/"train.bin").read_bytes()).hexdigest()),indent=2))
    print(len(docs),"distinct source documents prepared",flush=True)
if __name__=="__main__":prepare()
