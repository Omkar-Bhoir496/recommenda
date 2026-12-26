"""Command-line entry points for demo, ingestion, training, and serving."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from .data import demo_data, ingest_amazon, save_data
from .train import train
from .retail import ingest_retail


def main():
    parser = argparse.ArgumentParser(prog="recommenda")
    sub = parser.add_subparsers(dest="command", required=True)
    def train_args(p):
        p.add_argument("--data", type=Path, default=Path("data/prepared"))
        p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--factors", type=int, default=32)
        p.add_argument("--candidate-k", type=int, default=80)
        p.add_argument("--k", type=int, default=10)
        p.add_argument("--max-eval-users", type=int, default=1000)
        p.add_argument("--max-rank-users", type=int, default=1200)
        p.add_argument("--threshold", type=float, default=4.)
        p.add_argument("--catalog-policy",choices=["observed","static"],default="observed")
        p.add_argument("--lambdamart",action="store_true",help="Compare optional LightGBM ranker on validation queries")
    demo = sub.add_parser("demo", help="Generate explicitly synthetic data and train")
    train_args(demo)
    demo.add_argument("--users", type=int, default=420)
    p = sub.add_parser("train")
    train_args(p)
    ingest = sub.add_parser("ingest-amazon", help="Import official Amazon review and metadata JSONL/JSONL.GZ")
    ingest.add_argument("--reviews", required=True, type=Path)
    ingest.add_argument("--metadata", required=True, type=Path)
    ingest.add_argument("--data", default=Path("data/prepared"), type=Path)
    ingest.add_argument("--user-fraction", type=float, default=1.)
    ingest.add_argument("--max-events", type=int)
    hf = sub.add_parser("ingest-hf", help="Stream projected Amazon Parquet columns from Hugging Face")
    hf.add_argument("--category", default="Electronics")
    hf.add_argument("--data", type=Path, default=Path("data/electronics-hf"))
    hf.add_argument("--user-fraction",type=float,default=.003)
    hf.add_argument("--review-shards",type=int,help="Seeded review-shard subset for a quicker pilot; omit for full scan")
    hf.add_argument("--seed",type=int,default=42)
    hf.add_argument("--metadata-mode",choices=["lean","rich"],default="lean")
    hf.add_argument("--revision",default="main")
    retail = sub.add_parser("ingest-retail", help="Import an official UCI Online Retail XLSX/CSV")
    retail.add_argument("--input", required=True, type=Path)
    retail.add_argument("--data", default=Path("data/retail"), type=Path)
    retail.add_argument("--user-fraction", type=float, default=1.)
    retail.add_argument("--source-note",default="UCI Online Retail supplied file")
    serve = sub.add_parser("serve")
    serve.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "ingest-amazon":
        ingest_amazon(args.reviews, args.metadata, args.data, args.user_fraction, args.max_events)
        print(f"Prepared data in {args.data}")
    elif args.command == "ingest-hf":
        from .hf_ingest import ingest_hf
        ingest_hf(args.category,args.data,user_fraction=args.user_fraction,review_shards=args.review_shards,
                  seed=args.seed,metadata_mode=args.metadata_mode,revision=args.revision)
    elif args.command == "ingest-retail":
        ingest_retail(args.input, args.data, args.user_fraction, source_note=args.source_note)
        print(f"Prepared UCI retail data in {args.data}")
    elif args.command in ("train", "demo"):
        if min(args.max_eval_users, args.max_rank_users, args.k, args.candidate_k, args.factors) < 1:
            parser.error("Training counts must be positive")
        if args.command == "demo":
            if args.users < 20:
                parser.error("Demo requires at least 20 users")
            events, items = demo_data(seed=args.seed, n_users=args.users)
            save_data(args.data, events, items, {"kind": "synthetic_demo", "seed": args.seed,
                                                "warning": "Synthetic fixture; not real-market performance"})
        report = train(args.data, args.artifacts, seed=args.seed, factors=args.factors,
                       candidate_k=args.candidate_k, k=args.k, max_eval_users=args.max_eval_users,
                       max_rank_users=args.max_rank_users, threshold=args.threshold,
                       catalog_policy=args.catalog_policy,use_lambdamart=args.lambdamart)
        print(json.dumps({"version": report["model_version"], "source": report["dataset"]["source"],
                          "users": report["evaluated_users"], "models": report["models"],
                          "ranker": report["ranker"]}, indent=2))
    else:
        import uvicorn
        os.environ["RECOMMENDA_ARTIFACTS"] = str(args.artifacts.resolve())
        uvicorn.run("recommenda.api:app_factory", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
