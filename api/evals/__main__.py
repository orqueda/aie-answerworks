"""Command line: build a dataset, run a variant, compare two reports.

    uv run python -m evals build-demo --source PATH/TO/SAMPLE_REPO --out DIR
    uv run python -m evals run --dataset DIR --variant evals/variants/dense.yaml
    uv run python -m evals compare reports/a.json reports/b.json

`run` reads EVAL_EMAIL and EVAL_PASSWORD (an administrator, who may create corpora) from the
environment. It refuses hosted embedding models unless `--allow-hosted` is given.
"""

import argparse
import os
import sys
from pathlib import Path

import httpx

from evals import dataset, report, runner, variant
from evals.client import EvalClient
from evals.sources import azure_demo

DEFAULT_REPORTS = Path("eval-reports")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("build-demo", help="convert the sample app's data into a dataset")
    demo.add_argument("--source", type=Path, required=True)
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--limit", type=int, default=None)

    run = sub.add_parser("run", help="evaluate one variant")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--variant", type=Path, required=True)
    run.add_argument("--base-url", default="http://localhost:8000")
    run.add_argument("--out", type=Path, default=DEFAULT_REPORTS)
    run.add_argument("--cache", type=Path, default=DEFAULT_REPORTS / "cache")
    run.add_argument("--no-cache", action="store_true")
    run.add_argument("--limit", type=int, default=None, help="only the first N questions")
    run.add_argument("--allow-hosted", action="store_true", help="allow paid embedding calls")

    compare = sub.add_parser("compare", help="paired comparison of two reports")
    compare.add_argument("base", type=Path)
    compare.add_argument("other", type=Path)
    return parser


def main(argv: list[str] | None = None, http: httpx.Client | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-demo":
        count = azure_demo.convert(args.source, args.out, args.limit)
        print(f"wrote {count} questions to {args.out}")
        return 0
    if args.command == "compare":
        print(report.compare(report.load(args.base), report.load(args.other)))
        return 0

    email, password = os.environ.get("EVAL_EMAIL"), os.environ.get("EVAL_PASSWORD")
    if not email or not password:
        print("Error: set EVAL_EMAIL and EVAL_PASSWORD (an administrator)", file=sys.stderr)
        return 2
    client = EvalClient(http or httpx.Client(base_url=args.base_url, timeout=120))
    try:
        client.login(email, password)
        result = runner.run(
            client,
            dataset.load(args.dataset),
            variant.load(args.variant),
            cache_dir=None if args.no_cache else args.cache,
            allow_hosted=args.allow_hosted,
            limit=args.limit,
            log=lambda line: print(line, file=sys.stderr),
        )
    except (runner.HostedCallRefused, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    path = report.save(result, args.out)
    print(report.summary_table(result))
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
