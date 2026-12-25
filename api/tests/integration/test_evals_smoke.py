"""The harness end to end on a tiny synthetic dataset, with the fake embedding provider."""

import io
import tempfile
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.main import app
from evals import __main__ as cli
from evals import dataset, report, runner, variant
from evals.client import ApiError, EvalClient
from evals.dataset import Card, Evidence, Question
from tests.auth_helpers import PASSWORD
from tests.rag_helpers import RagTestCase

PENGUINS = "Penguins live in Antarctica and eat fish. Penguins huddle together to stay warm."
VOLCANOES = "Volcanoes erupt molten lava from magma chambers beneath the crust of the planet."
# The fake embedding only scores a text high against itself, so each question is one chunk's text.
PENGUIN_CHUNK = "Penguins live in Antarctica and eat fish."
VOLCANO_CHUNK = "Volcanoes erupt molten lava from magma chambers beneath the"


def build(root: Path) -> None:
    questions = [
        Question(
            id="q1",
            question=PENGUIN_CHUNK,
            slice="facts",
            evidence=[Evidence(document="penguins.txt", text=PENGUINS)],
        ),
        Question(
            id="q2",
            question=VOLCANO_CHUNK,
            slice="facts",
            evidence=[Evidence(document="volcanoes.txt", text=VOLCANOES)],
        ),
        Question(id="q3", question="Who won the race in 1850?", answerable=False),
    ]
    docs = {"penguins.txt": PENGUINS.encode(), "volcanoes.txt": VOLCANOES.encode()}
    dataset.write(root, Card(id="tiny", title="Tiny"), questions, docs)


class TestEvalSmoke(RagTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        build(self.root / "data")
        self.dataset = dataset.load(self.root / "data")
        self.client = TestClient(app)
        self.api = EvalClient(self.client)
        self.api.login("admin@example.com", PASSWORD)

    def run_variant(self, **fields):
        spec = variant.Variant(name="smoke", embedding="fake-a", chunking="small", **fields)
        return runner.run(self.api, self.dataset, spec, cache_dir=self.root / "cache")

    def test_dense_run_scores_each_question(self):
        result = self.run_variant(mode="dense", top_k=5, ks=[1, 5])
        self.assertEqual(result["unanswerable_skipped"], 1)
        self.assertEqual(result["summary"]["overall"]["questions"], 2)
        self.assertEqual(result["summary"]["overall"]["hit@1"]["mean"], 1.0)
        self.assertEqual({q["slice"] for q in result["questions"]}, {"facts"})
        self.assertEqual(result["resolved"]["provider"], "fake")

    def test_second_run_uses_the_cache_and_documents_are_not_uploaded_twice(self):
        first = self.run_variant(top_k=3, ks=[3])
        second = self.run_variant(top_k=3, ks=[3])
        self.assertEqual(first["cache"], {"hits": 0, "searches": 2})
        self.assertEqual(second["cache"], {"hits": 2, "searches": 0})
        self.assertEqual(first["summary"]["overall"], second["summary"]["overall"])
        corpus = next(
            c for c in self.api.corpora() if c["name"] == runner.corpus_name(self.dataset)
        )
        self.assertEqual(len(self.api.documents(corpus["id"])), 2)

    def test_new_index_is_added_to_existing_documents(self):
        self.run_variant(top_k=3, ks=[3])
        spec = variant.Variant(name="b", embedding="fake-b", chunking="small", top_k=3, ks=[3])
        runner.run(self.api, self.dataset, spec, cache_dir=None)
        corpus = next(
            c for c in self.api.corpora() if c["name"] == runner.corpus_name(self.dataset)
        )
        for document in self.api.documents(corpus["id"]):
            self.assertEqual(
                {i["embedding_name"] for i in document["indexes"]}, {"fake-a", "fake-b"}
            )

    def test_limit_keeps_the_first_questions(self):
        spec = variant.Variant(name="smoke", embedding="fake-a", chunking="small", top_k=3, ks=[3])
        result = runner.run(self.api, self.dataset, spec, limit=1)
        self.assertEqual([q["id"] for q in result["questions"]], ["q1"])

    def test_hosted_embedding_is_refused_without_opt_in(self):
        self.settings.rag.embedding_models["fake-a"].provider = "openai"
        spec = variant.Variant(name="paid", embedding="fake-a", chunking="small", ks=[1])
        with self.assertRaisesRegex(runner.HostedCallRefused, "hosted provider"):
            runner.run(self.api, self.dataset, spec)

    def test_unknown_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "embedding"):
            runner.resolve(self.api, variant.Variant(name="x", embedding="nope"))
        with self.assertRaisesRegex(ValueError, "chunking"):
            runner.resolve(self.api, variant.Variant(name="x", chunking="nope"))

    def test_api_errors_are_reported(self):
        with self.assertRaisesRegex(ApiError, "401"):
            EvalClient(self.client).options()

    def test_chunk_pages_are_all_read(self):
        long_text = " ".join(f"word{n}" for n in range(1200))
        self.settings.rag.chunking_strategies["tiny"] = type(
            self.settings.rag.chunking_strategies["small"]
        )(method="fixed", size=20, overlap=0)
        corpus = self.api.create_corpus("paging", "")
        document = self.api.upload(corpus["id"], "long.txt", long_text.encode(), "fake-a", "tiny")
        self.assertGreater(len(self.api.chunks(document["id"])), 200)

    def test_command_line_run_and_compare(self):
        variants = self.root / "variants"
        variants.mkdir()
        (variants / "a.yaml").write_text(
            "name: a\nembedding: fake-a\nchunking: small\nmode: dense\ntop_k: 3\nks: [3]\n"
        )
        (variants / "b.yaml").write_text(
            "name: b\nembedding: fake-a\nchunking: small\nmode: lexical\ntop_k: 3\nks: [3]\n"
        )
        env = {"EVAL_EMAIL": "admin@example.com", "EVAL_PASSWORD": PASSWORD}
        out = self.root / "reports"
        for name in ("a", "b"):
            argv = [
                "run",
                "--dataset",
                str(self.root / "data"),
                "--variant",
                str(variants / f"{name}.yaml"),
                "--out",
                str(out),
                "--cache",
                str(self.root / "c"),
                "--limit",
                "2",
            ]
            with self.patch_env(env), self.capture() as stdout:
                self.assertEqual(cli.main(argv, http=self.client), 0)
            self.assertIn(f"### {name} on tiny", stdout.getvalue())
        with self.capture() as stdout:
            self.assertEqual(
                cli.main(["compare", str(out / "tiny--a.json"), str(out / "tiny--b.json")]), 0
            )
        self.assertIn("b against a", stdout.getvalue())
        self.assertTrue(report.load(out / "tiny--a.json")["questions"])

    def test_command_line_errors(self):
        argv = ["run", "--dataset", str(self.root / "data"), "--variant", str(self.root / "v.yaml")]
        with self.patch_env({"EVAL_EMAIL": "", "EVAL_PASSWORD": ""}), self.capture():
            self.assertEqual(cli.main(argv, http=self.client), 2)
        (self.root / "v.yaml").write_text("name: x\nembedding: nope\n")
        env = {"EVAL_EMAIL": "admin@example.com", "EVAL_PASSWORD": PASSWORD}
        with self.patch_env(env), self.capture():
            self.assertEqual(cli.main(argv, http=self.client), 2)

    # small helpers so the CLI tests do not touch the real environment or terminal
    def patch_env(self, values):
        import os
        from unittest import mock

        return mock.patch.dict(os.environ, values)

    def capture(self):
        import contextlib

        stdout = io.StringIO()
        manager = contextlib.redirect_stdout(stdout)

        class Both:
            def __enter__(inner):
                manager.__enter__()
                return stdout

            def __exit__(inner, *exc):
                return manager.__exit__(*exc)

        return Both()


class TestBuildDemo(RagTestCase):
    def test_converts_a_clone_layout_and_drops_unlocatable_citations(self):
        from tests.rag_helpers import pdf_bytes

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            (source / "data").mkdir(parents=True)
            (source / "evals").mkdir()
            (source / "data" / "plan.pdf").write_bytes(
                pdf_bytes("The deductible is 500 dollars per year")
            )
            (source / "data" / "overview.md").write_text("Zava makes fine widgets for everyone.")
            (source / "data" / "notes.json").write_text("{}")
            rows = [
                {"question": "deductible?", "truth": "It is 500. [plan.pdf#page=1]"},
                {"question": "both?", "truth": "Yes. [plan.pdf#page=1][overview.md]"},
                {"question": "bad page", "truth": "No. [plan.pdf#page=9]"},
                {"question": "bad file", "truth": "No. [missing.pdf#page=1]"},
            ]
            import json

            (source / "evals" / "ground_truth.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n"
            )
            count = cli.main(
                ["build-demo", "--source", str(source), "--out", str(Path(tmp) / "out")]
            )
            self.assertEqual(count, 0)
            loaded = dataset.load(Path(tmp) / "out")
            self.assertEqual([q.id for q in loaded.questions], ["demo-001", "demo-002"])
            self.assertEqual(loaded.questions[0].slice, "single-source")
            self.assertEqual(loaded.questions[1].slice, "multi-source")
            self.assertNotIn("[", loaded.questions[0].reference_answer)
            self.assertEqual(set(loaded.documents), {"plan.pdf", "overview.md"})
            limited = cli.main(
                [
                    "build-demo",
                    "--source",
                    str(source),
                    "--out",
                    str(Path(tmp) / "o2"),
                    "--limit",
                    "1",
                ]
            )
            self.assertEqual(limited, 0)
            self.assertEqual(len(dataset.load(Path(tmp) / "o2").questions), 1)


_ = httpx  # imported for type clarity of the shared client
