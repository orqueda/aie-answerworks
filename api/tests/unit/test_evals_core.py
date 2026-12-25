import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from evals import dataset, metrics, overlap, report, stats, variant
from evals.dataset import Card, Evidence, Question

TEXT = "Penguins live in Antarctica and eat fish every single day of the year."


class TestOverlap(unittest.TestCase):
    def test_chunk_inside_evidence_is_relevant(self):
        chunk = overlap.shingles("penguins live in antarctica and eat fish")
        self.assertTrue(overlap.is_relevant(chunk, overlap.shingles(TEXT)))

    def test_evidence_inside_larger_chunk_is_relevant(self):
        chunk = overlap.shingles("Intro words. " + TEXT + " More words after it, to pad.")
        self.assertTrue(overlap.is_relevant(chunk, overlap.shingles(TEXT)))

    def test_unrelated_and_empty_text_is_not(self):
        other = overlap.shingles("Volcanoes erupt molten lava from magma chambers below")
        self.assertFalse(overlap.is_relevant(other, overlap.shingles(TEXT)))
        self.assertEqual(overlap.overlap(set(), overlap.shingles(TEXT)), 0.0)
        self.assertEqual(overlap.shingles("   "), set())

    def test_short_text_is_one_run(self):
        self.assertEqual(overlap.shingles("two words"), {("two", "words")})


class TestMetrics(unittest.TestCase):
    # ranks: miss, evidence 0, miss, evidence 1
    RELEVANT = [[], [0], [], [1]]

    def test_rank_metrics(self):
        self.assertEqual(metrics.first_relevant_rank(self.RELEVANT), 2)
        self.assertIsNone(metrics.first_relevant_rank([[], []]))
        self.assertEqual(metrics.hit_rate(self.RELEVANT, 1), 0.0)
        self.assertEqual(metrics.hit_rate(self.RELEVANT, 2), 1.0)
        self.assertEqual(metrics.reciprocal_rank(self.RELEVANT, 4), 0.5)
        self.assertEqual(metrics.reciprocal_rank(self.RELEVANT, 1), 0.0)

    def test_recall_counts_evidence_found(self):
        self.assertEqual(metrics.recall(self.RELEVANT, 2, 2), 0.5)
        self.assertEqual(metrics.recall(self.RELEVANT, 4, 2), 1.0)

    def test_ndcg_hand_computed(self):
        # gains at ranks 2 and 4: 1/log2(3) + 1/log2(5); ideal for two passages: 1 + 1/log2(3)
        expected = (1 / 1.5849625007 + 1 / 2.3219280949) / (1 + 1 / 1.5849625007)
        self.assertAlmostEqual(metrics.ndcg(self.RELEVANT, 4, 2), expected, places=6)
        self.assertEqual(metrics.ndcg([[0], [1]], 2, 2), 1.0)
        self.assertEqual(metrics.ndcg([[], []], 2, 1), 0.0)

    def test_document_metrics(self):
        docs = ["a.pdf", "b.pdf", "a.pdf"]
        self.assertEqual(metrics.document_hit_rate(docs, {"b.pdf"}, 1), 0.0)
        self.assertEqual(metrics.document_hit_rate(docs, {"b.pdf"}, 2), 1.0)
        self.assertEqual(metrics.document_recall(docs, {"a.pdf", "c.pdf"}, 3), 0.5)

    def test_question_metrics_keys(self):
        values = metrics.question_metrics(self.RELEVANT, ["a"] * 4, {"a"}, 2, [1, 4])
        self.assertEqual(values["hit@1"], 0.0)
        self.assertEqual(values["recall@4"], 1.0)
        self.assertEqual(len(values), 12)


class TestStats(unittest.TestCase):
    def test_bootstrap_is_seeded_and_brackets_the_mean(self):
        values = [0.0, 1.0] * 20
        first = stats.bootstrap_ci(values)
        self.assertEqual(first, stats.bootstrap_ci(values))
        mean, low, high = first
        self.assertEqual(mean, 0.5)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual(stats.bootstrap_ci([]), (0.0, 0.0, 0.0))

    def test_paired_difference(self):
        mean, low, high = stats.paired_difference([0.0] * 30, [1.0] * 30)
        self.assertEqual((mean, low, high), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            stats.paired_difference([0.0], [0.0, 1.0])

    def test_percentile(self):
        self.assertEqual(stats.percentile([5, 1, 3], 0.5), 3)
        self.assertEqual(stats.percentile([], 0.5), 0.0)
        self.assertEqual(stats.percentile([1, 2], 1.0), 2)


def make_dataset(root: Path) -> None:
    questions = [
        Question(
            id="q1",
            question="Where do penguins live?",
            evidence=[Evidence(document="a.txt", text=TEXT)],
        ),
        Question(id="q2", question="Who won in 1850?", answerable=False),
    ]
    dataset.write(root, Card(id="tiny", title="Tiny"), questions, {"a.txt": TEXT.encode()})


class TestDataset(unittest.TestCase):
    def test_round_trip_and_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root)
            loaded = dataset.load(root)
            self.assertEqual([q.id for q in loaded.questions], ["q1", "q2"])
            self.assertEqual([q.id for q in loaded.retrieval_questions], ["q1"])
            self.assertEqual(len(loaded.version), 16)
            (root / "documents" / "a.txt").write_text("changed")
            self.assertNotEqual(dataset.load(root).version, loaded.version)

    def test_rejects_bad_labels(self):
        with self.assertRaises(ValidationError):
            Question(id="x", question="q")  # answerable without evidence
        with self.assertRaises(ValidationError):
            Question(
                id="x", question="q", answerable=False, evidence=[Evidence(document="a", text="t")]
            )

    def test_rejects_unknown_document_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root)
            line = {"id": "q3", "question": "q", "evidence": [{"document": "zzz", "text": "t"}]}
            with (root / "questions.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")
            with self.assertRaisesRegex(ValueError, "unknown document"):
                dataset.load(root)

    def test_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root)
            first = (root / "questions.jsonl").read_text().splitlines()[0]
            (root / "questions.jsonl").write_text(first + "\n" + first + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                dataset.load(root)


class TestVariant(unittest.TestCase):
    def test_load_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.yaml"
            path.write_text("name: dense\nmode: hybrid\ntop_k: 5\nks: [1, 5]\n")
            loaded = variant.load(path)
            self.assertEqual(loaded.cache_fields()["mode"], "hybrid")
        with self.assertRaises(ValidationError):
            variant.Variant(name="x", top_k=3, ks=[5])
        with self.assertRaises(ValidationError):
            variant.Variant(name="x", ks=[])
        with self.assertRaises(ValidationError):
            variant.Variant(name="bad name")


def fake_report(name, values):
    return {
        "commit": "abc",
        "dataset": {"id": "tiny", "version": "v"},
        "variant": {"name": name, "mode": None, "top_k": 10},
        "resolved": {"embedding": "e", "chunking": "c"},
        "summary": {
            "overall": {"questions": len(values), "hit@5": {"mean": 0.5, "low": 0.1, "high": 0.9}},
            "slices": {
                "general": {"questions": 1, "hit@5": {"mean": 0.5, "low": 0.1, "high": 0.9}}
            },
            "latency_ms": {"p50": 1.0, "p95": 2.0},
        },
        "questions": [{"id": f"q{i}", "metrics": {"hit@5": v}} for i, v in enumerate(values)],
    }


class TestReport(unittest.TestCase):
    def test_summary_table_lists_slices(self):
        text = report.summary_table(fake_report("a", [1.0]))
        self.assertIn("| all | 1 |", text)
        self.assertIn("| general | 1 |", text)
        self.assertIn("p95 2.0 ms", text)

    def test_compare_marks_clear_differences(self):
        base, other = fake_report("a", [0.0] * 20), fake_report("b", [1.0] * 20)
        text = report.compare(base, other)
        self.assertIn("+1.000", text)
        self.assertIn(" *", text)
        same = report.compare(base, fake_report("c", [0.0] * 20))
        self.assertNotIn(" *", same.split("|---|")[1])

    def test_compare_rejects_other_datasets(self):
        other = fake_report("b", [1.0])
        other["dataset"] = {"id": "x", "version": "v"}
        with self.assertRaises(ValueError):
            report.compare(fake_report("a", [1.0]), other)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = report.save(fake_report("a", [1.0]), Path(tmp) / "out")
            self.assertEqual(path.name, "tiny--a.json")
            self.assertEqual(report.load(path)["variant"]["name"], "a")


class TestGitCommit(unittest.TestCase):
    def test_falls_back_when_git_is_unavailable(self):
        from unittest import mock

        from evals import runner

        with mock.patch("evals.runner.subprocess.run", side_effect=OSError):
            self.assertEqual(runner.git_commit(), "unknown")
