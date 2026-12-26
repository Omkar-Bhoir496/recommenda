"""Train an actual Amazon Reviews 2023 category from the official research host.
Defaults to Digital_Music (manageable full category); Electronics is optional.
Review and metadata files remain local, and only aggregate reports are exported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

from recommenda.data import ingest_amazon
from recommenda.train import train

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
CATEGORIES = ("Digital_Music", "Gift_Cards", "Electronics")


def download(url, path):
    if path.exists():
        return
    tmp=path.with_suffix(path.suffix+".part")
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"Recommenda research benchmark/1.0"})
        with urllib.request.urlopen(req,timeout=90) as src,tmp.open("wb") as dst:
            shutil.copyfileobj(src,dst)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--category",choices=CATEGORIES,default="Digital_Music")
    p.add_argument("--work",type=Path,default=Path("data/amazon-release"))
    p.add_argument("--report",type=Path,default=Path("artifacts/amazon-release-report.json"))
    p.add_argument("--user-fraction",type=float,default=1.)
    p.add_argument("--max-events",type=int)
    p.add_argument("--max-rank-users",type=int,default=650)
    p.add_argument("--max-eval-users",type=int,default=800)
    p.add_argument("--lambdamart",action="store_true")
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    cat=args.category
    reviews=args.work/f"{cat}.jsonl.gz"
    metadata=args.work/f"meta_{cat}.jsonl.gz"
    review_url=f"{BASE}/review_categories/{reviews.name}"
    meta_url=f"{BASE}/meta_categories/{metadata.name}"
    download(review_url,reviews)
    download(meta_url,metadata)
    prepared=args.work/"prepared"
    ingest_amazon(reviews,metadata,prepared,args.user_fraction,args.max_events)
    source_path=prepared/"source.json"
    source=json.loads(source_path.read_text())
    source.update({"category":cat,"source_url":"https://amazon-reviews-2023.github.io/",
                   "review_url":review_url,"metadata_url":meta_url,
                   "review_sha256":digest(reviews),"metadata_sha256":digest(metadata),
                   "source_note":f"Official Amazon Reviews 2023 {cat} category; user fraction {args.user_fraction}; event cap {args.max_events}",
                   "paper":"Hou et al., Bridging Language and Items for Retrieval and Recommendation (2024), arXiv:2403.03952"})
    source_path.write_text(json.dumps(source,indent=2),encoding="utf-8")
    report=train(prepared,args.work/"artifacts",factors=24,candidate_k=80,k=10,max_eval_users=args.max_eval_users,
                 max_rank_users=args.max_rank_users,use_lambdamart=args.lambdamart,catalog_policy="observed")
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("RECOMMENDA_BENCHMARK_JSON="+json.dumps(report,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
