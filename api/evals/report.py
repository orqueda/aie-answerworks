"""Write reports and compare two of them."""

import json
from pathlib import Path
from typing import Any

from evals.stats import paired_difference

HEADLINE = ["hit@5", "recall@5", "mrr@10", "ndcg@10", "doc_hit@5"]


def save(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{report['dataset']['id']}--{report['variant']['name']}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path


def load(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def _cell(stat: dict[str, float]) -> str:
    return f"{stat['mean']:.3f} ({stat['low']:.3f} to {stat['high']:.3f})"


def summary_table(report: dict[str, Any]) -> str:
    """Markdown for one report: the headline metrics overall and per slice."""
    columns = [m for m in HEADLINE if m in report["summary"]["overall"]]
    lines = [
        f"### {report['variant']['name']} on {report['dataset']['id']}",
        "",
        f"embedding `{report['resolved']['embedding']}`, "
        f"chunking `{report['resolved']['chunking']}`, "
        f"mode `{report['variant']['mode'] or 'default'}`, top_k {report['variant']['top_k']}, "
        f"commit {report['commit']}",
        "",
        "| slice | questions | " + " | ".join(columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    groups = {"all": report["summary"]["overall"], **report["summary"]["slices"]}
    for name, group in groups.items():
        cells = " | ".join(_cell(group[m]) for m in columns)
        lines.append(f"| {name} | {group['questions']} | {cells} |")
    latency = report["summary"]["latency_ms"]
    lines += ["", f"search latency p50 {latency['p50']} ms, p95 {latency['p95']} ms"]
    return "\n".join(lines)


def compare(base: dict[str, Any], other: dict[str, Any]) -> str:
    """Markdown with the paired difference of `other` against `base` on shared questions."""
    if base["dataset"] != other["dataset"]:
        raise ValueError("reports are for different datasets")
    base_by_id = {q["id"]: q for q in base["questions"]}
    shared = [q for q in other["questions"] if q["id"] in base_by_id]
    lines = [
        f"### {other['variant']['name']} against {base['variant']['name']}",
        "",
        f"{len(shared)} shared questions; difference is other minus base, with a 95% interval.",
        "",
        "| metric | base | other | difference |",
        "|---|---|---|---|",
    ]
    for name in HEADLINE:
        if not shared or name not in shared[0]["metrics"]:
            continue
        a = [base_by_id[q["id"]]["metrics"][name] for q in shared]
        b = [q["metrics"][name] for q in shared]
        mean, low, high = paired_difference(a, b)
        verdict = "" if low <= 0 <= high else " *"
        lines.append(
            f"| {name} | {sum(a) / len(a):.3f} | {sum(b) / len(b):.3f} | "
            f"{mean:+.3f} ({low:+.3f} to {high:+.3f}){verdict} |"
        )
    lines += ["", "`*` the interval excludes zero; otherwise the difference is inconclusive."]
    return "\n".join(lines)
