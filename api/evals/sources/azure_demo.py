"""Convert the sample data of the public Azure search sample app into the dataset format.

Only files on disk are read: the PDFs and Markdown in its `data/` folder and the question and
answer pairs in `evals/ground_truth.jsonl`. Each reference answer ends with citations such as
`[file.pdf#page=7]`; the evidence for a question is the text of those pages.
"""

import io
import json
import re
from pathlib import Path

from pypdf import PdfReader

from evals.dataset import Card, Evidence, Question, write

CITATION = re.compile(r"\[([^\[\]#]+?)(?:#page=(\d+))?\]")
SUFFIXES = {".pdf", ".md", ".txt"}


def page_texts(data: bytes) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]


def evidence_for(
    truth: str, documents: dict[str, bytes], pages: dict[str, list[str]]
) -> list[Evidence]:
    out: list[Evidence] = []
    seen: set[tuple[str, int | None]] = set()
    for name, page in CITATION.findall(truth):
        number = int(page) if page else None
        if name not in documents or (name, number) in seen:
            continue
        seen.add((name, number))
        if name.endswith(".pdf"):
            if number is None or not 1 <= number <= len(pages[name]):
                continue
            text = pages[name][number - 1]
        else:
            text = documents[name].decode(errors="replace")
        if text.strip():
            out.append(Evidence(document=name, text=text))
    return out


def convert(source: Path, target: Path, limit: int | None = None) -> int:
    """Write the dataset to `target`; returns the number of questions kept."""
    documents = {
        f.name: f.read_bytes()
        for f in sorted((source / "data").iterdir())
        if f.is_file() and f.suffix.lower() in SUFFIXES
    }
    pages = {name: page_texts(data) for name, data in documents.items() if name.endswith(".pdf")}
    lines = (source / "evals" / "ground_truth.jsonl").read_text().splitlines()
    questions: list[Question] = []
    for number, line in enumerate(filter(None, lines), 1):
        row = json.loads(line)
        evidence = evidence_for(row["truth"], documents, pages)
        if not evidence:
            continue  # a citation that cannot be located is not a usable label
        answer = CITATION.sub("", row["truth"]).strip()
        kind = "multi-source" if len({e.document for e in evidence}) > 1 else "single-source"
        questions.append(
            Question(
                id=f"demo-{number:03d}",
                question=row["question"],
                slice=kind,
                reference_answer=answer,
                evidence=evidence,
            )
        )
        if limit and len(questions) >= limit:
            break
    card = Card(
        id="azure-demo",
        title="Sample documents and questions of a public search sample app",
        source="Files read from a local clone; no service of that project is called.",
        license="MIT (the sample repository's license)",
        labeling=(
            "Evidence is the text of the pages cited by each reference answer. Questions whose "
            "citations cannot be located were dropped."
        ),
        notes="Generated and easy: use it as a smoke and regression set, not to rank models.",
    )
    write(target, card, questions, documents)
    return len(questions)
