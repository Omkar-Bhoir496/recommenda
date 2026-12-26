"""Reproducible official UCI benchmark runner.
Run in a normal internet-enabled environment; raw data stays out of Git.
Only aggregate report is exported for publication.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile
from recommenda.retail import ingest_retail, DOWNLOAD_URL
from recommenda.train import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=Path("data/uci-release"))
    p.add_argument("--report",type=Path,default=Path("artifacts/uci-release-report.json"))
    p.add_argument("--xlsx",type=Path,help="Use a locally downloaded official workbook instead")
    p.add_argument("--lambdamart",action="store_true")
    p.add_argument("--max-eval-users",type=int,default=1500)
    p.add_argument("--max-rank-users",type=int,default=1200)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    if args.xlsx:
        workbook=args.xlsx
    else:
        archive=args.work/"online-retail.zip"
        request=urllib.request.Request(DOWNLOAD_URL,headers={"User-Agent":"Recommenda research benchmark/1.0"})
        with urllib.request.urlopen(request,timeout=90) as response, archive.open("wb") as out:
            shutil.copyfileobj(response,out)
        with ZipFile(archive) as z:
            members=[n for n in z.namelist() if n.lower().endswith(".xlsx") and not n.startswith("__MACOSX")]
            if len(members)!=1:
                raise ValueError(f"Expected one workbook, found {len(members)}")
            workbook=args.work/"Online Retail.xlsx"
            with z.open(members[0]) as src, workbook.open("wb") as dst:
                shutil.copyfileobj(src,dst)
    ingest_retail(workbook,args.work/"prepared",source_note="Official UCI Online Retail workbook (full input)")
    source_path=args.work/"prepared/source.json"
    source=json.loads(source_path.read_text())
    # Guard against accidentally calling a tiny fixture a full benchmark.
    if source["raw_rows"] < 500000:
        raise ValueError(f"Expected full workbook with over 500,000 raw rows, got {source['raw_rows']}")
    with workbook.open("rb") as f:
        source["input_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    source_path.write_text(json.dumps(source,indent=2),encoding="utf-8")
    report=train(args.work/"prepared",args.work/"artifacts",factors=32,candidate_k=100,k=10,
                 max_eval_users=args.max_eval_users,max_rank_users=args.max_rank_users,
                 use_lambdamart=args.lambdamart,catalog_policy="observed")
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    # A compact single line lets CI verification inspect measured metrics and source.
    print("RECOMMENDA_BENCHMARK_JSON="+json.dumps(report,separators=(",",":")),flush=True)
    print("Saved aggregate report:",args.report)


if __name__=="__main__":
    main()
