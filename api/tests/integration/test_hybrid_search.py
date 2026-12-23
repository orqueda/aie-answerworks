"""Dense, lexical and hybrid retrieval through /rag/search and chat."""

import unittest
from unittest.mock import patch

from app.services.rag import retriever
from tests.rag_helpers import PENGUINS, VOLCANOES, RagTestCase

CODE = "Invoice code QX7731 must be filed before the audit."
FILLER = "Quarterly audit notes and filing guidance for finance."


class HybridCase(RagTestCase):
    def setUp(self):
        super().setUp()
        self.upload(self.alice, "penguins.txt", PENGUINS)
        self.upload(self.alice, "volcanoes.txt", VOLCANOES)
        self.upload(self.alice, "codes.txt", CODE)
        self.upload(self.alice, "filler.txt", FILLER)

    def hits(self, query, **body):
        response = self.search(self.alice, query, **body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


class TestLexicalSearch(HybridCase):
    def test_an_exact_identifier_is_found_by_its_words(self):
        body = self.hits("QX7731", mode="lexical")

        self.assertEqual(body["mode"], "lexical")
        self.assertEqual([h["filename"] for h in body["hits"]], ["codes.txt"])
        self.assertEqual(body["hits"][0]["matched_by"], ["lexical"])
        self.assertGreater(body["hits"][0]["score"], 0)

    def test_more_matching_words_rank_higher_and_top_k_applies(self):
        body = self.hits("quarterly audit filing guidance", mode="lexical", top_k=1)

        self.assertEqual([h["filename"] for h in body["hits"]], ["filler.txt"])

    def test_no_matching_word_gives_no_hits(self):
        self.assertEqual(self.hits("zzzz yyyy", mode="lexical")["hits"], [])
        self.assertEqual(self.hits("?!", mode="lexical")["hits"], [])  # no words at all

    def test_the_question_is_not_embedded(self):
        with patch.object(retriever, "embed_query", side_effect=AssertionError("embedded")):
            body = self.hits("penguins Antarctica", mode="lexical")

        self.assertEqual(body["hits"][0]["filename"], "penguins.txt")

    def test_only_the_chosen_index_is_searched(self):
        self.upload(self.alice, "other.txt", "QX7731 again", embedding="fake-b")

        files = [h["filename"] for h in self.hits("QX7731", mode="lexical")["hits"]]
        other = [
            h["filename"] for h in self.hits("QX7731", mode="lexical", embedding="fake-b")["hits"]
        ]

        self.assertEqual(files, ["codes.txt"])
        self.assertEqual(other, ["other.txt"])


class TestHybridSearch(HybridCase):
    def test_a_passage_found_by_both_rankings_comes_first(self):
        body = self.hits("invoice code QX7731 audit", mode="hybrid")

        self.assertEqual(body["mode"], "hybrid")
        top = body["hits"][0]
        self.assertEqual(top["filename"], "codes.txt")
        self.assertEqual(top["matched_by"], ["dense", "lexical"])

    def test_dense_only_matches_are_kept_and_labelled(self):
        hits = self.hits("QX7731", mode="hybrid", top_k=10)["hits"]

        labels = {h["chunk_id"]: h["matched_by"] for h in hits}
        both = [h for h in hits if h["matched_by"] == ["dense", "lexical"]]
        self.assertEqual([h["filename"] for h in both], ["codes.txt"])
        self.assertIn(["dense"], labels.values())

    def test_scores_come_best_first_and_top_k_applies(self):
        hits = self.hits("quarterly audit", mode="hybrid", top_k=2)["hits"]

        self.assertEqual(len(hits), 2)
        self.assertGreaterEqual(hits[0]["score"], hits[1]["score"])

    def test_a_fusion_weight_of_zero_makes_hybrid_follow_the_other_ranking(self):
        query = "audit finance invoice"
        fusion = self.settings.rag.retrieval.fusion

        def names(**body):
            return [h["filename"] for h in self.hits(query, **body)["hits"]]

        fusion.dense_weight, fusion.lexical_weight = 1.0, 0.0
        dense_led = names(mode="hybrid")
        fusion.dense_weight, fusion.lexical_weight = 0.0, 1.0
        lexical_led = names(mode="hybrid")

        self.assertEqual(dense_led[0], names(mode="dense")[0])
        self.assertEqual(lexical_led[0], names(mode="lexical")[0])


class TestModeSelection(HybridCase):
    def test_the_configured_mode_is_used_when_the_request_names_none(self):
        self.settings.rag.retrieval.mode = "lexical"

        self.assertEqual(self.hits("QX7731")["mode"], "lexical")
        self.assertEqual(self.hits("QX7731", mode="dense")["mode"], "dense")

    def test_dense_is_the_default_and_marks_hits_dense(self):
        body = self.hits("where do penguins live")

        self.assertEqual(body["mode"], "dense")
        self.assertEqual(body["hits"][0]["matched_by"], ["dense"])

    def test_an_unknown_mode_is_rejected(self):
        self.assertEqual(self.search(self.alice, "x", mode="fuzzy").status_code, 422)

    def test_options_list_the_modes_and_the_default(self):
        body = self.client.get("/rag/options", headers=self.as_user(self.alice)).json()

        self.assertEqual(body["retrieval_modes"], ["dense", "lexical", "hybrid"])
        self.assertEqual(body["default_retrieval_mode"], "dense")


class TestAccessRuleHolds(HybridCase):
    def test_other_users_never_see_these_documents_in_any_mode(self):
        for mode in ("dense", "lexical", "hybrid"):
            with self.subTest(mode=mode):
                response = self.search(self.bob, "QX7731 penguins quarterly", mode=mode)
                self.assertEqual(self.hit_files(response), [])

    def test_a_revoked_grant_stops_lexical_and_hybrid_results_at_once(self):
        corpus = self.create_corpus("finance")
        self.upload(
            self.admin, "shared.txt", "Shared code ZR4410 for everyone", corpus_id=corpus["id"]
        )
        self.client.post(
            f"/corpora/{corpus['id']}/access",
            json={"user_id": str(self.bob.id)},
            headers=self.as_user(self.admin),
        )
        granted = self.hit_files(self.search(self.bob, "ZR4410", mode="lexical"))
        self.client.delete(
            f"/corpora/{corpus['id']}/access/{self.bob.id}", headers=self.as_user(self.admin)
        )

        revoked = {
            mode: self.hit_files(self.search(self.bob, "ZR4410", mode=mode))
            for mode in ("lexical", "hybrid")
        }

        self.assertEqual(granted, ["shared.txt"])
        self.assertEqual(revoked, {"lexical": [], "hybrid": []})


class TestEmbeddingPrefixes(RagTestCase):
    def test_passages_are_stored_with_their_prefix_and_questions_searched_with_theirs(self):
        model = self.settings.rag.embedding_models["fake-a"]
        model.document_prefix, model.query_prefix = "passage: ", "query: "

        upload = self.upload(self.alice, "penguins.txt", PENGUINS)
        chunk = self.client.get(
            f"/documents/{upload.json()['id']}/chunks", headers=self.as_user(self.alice)
        ).json()[0]
        embedded = [texts for _, texts in self.provider.embed_calls]
        self.search(self.alice, "where do penguins live")
        asked = [texts for _, texts in self.provider.embed_calls][len(embedded) :]

        self.assertEqual(chunk["embedding_document_prefix"], "passage: ")
        self.assertTrue(embedded[0][0].startswith("passage: "))
        self.assertEqual(asked, [["query: where do penguins live"]])

    def test_changing_the_document_prefix_leaves_old_chunks_unmatched_until_reindexed(self):
        self.upload(self.alice, "penguins.txt", PENGUINS)
        self.settings.rag.embedding_models["fake-a"].document_prefix = "passage: "

        self.assertEqual(self.hit_files(self.search(self.alice)), [])


class TestChatModes(HybridCase):
    def test_lexical_chat_puts_matching_passages_in_the_prompt_without_embedding(self):
        with patch.object(retriever, "embed_query", side_effect=AssertionError("embedded")):
            response = self.chat(
                self.alice, "which invoice code QX7731", use_rag=True, retrieval_mode="lexical"
            )

        self.assertEqual(response.status_code, 200, response.text)
        _, messages = self.provider.calls[-1]
        self.assertIn("[1] (codes.txt)", messages[-1].content)
        self.assertEqual(response.json()["citations"][0]["matched_by"], ["lexical"])

    def test_hybrid_chat_cites_with_both_rankings(self):
        response = self.chat(
            self.alice, "invoice code QX7731 audit", use_rag=True, retrieval_mode="hybrid"
        )

        self.assertEqual(response.json()["citations"][0]["matched_by"], ["dense", "lexical"])

    def test_an_unknown_chat_mode_is_rejected(self):
        response = self.chat(self.alice, "hi", use_rag=True, retrieval_mode="fuzzy")

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
