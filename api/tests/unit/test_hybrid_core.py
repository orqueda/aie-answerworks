"""Rank fusion, query terms and the plain-Python keyword scorer."""

import unittest

from pydantic import ValidationError

from app.core.settings import FusionConfig, RetrievalConfig
from app.services.rag.fusion import reciprocal_rank_fusion
from app.services.rag.text_search import keyword_scores, query_terms


class TestReciprocalRankFusion(unittest.TestCase):
    def test_items_in_both_rankings_beat_items_in_one(self):
        merged = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d"]], [1.0, 1.0], k=60)

        self.assertEqual([item for item, _ in merged], ["c", "a", "b", "d"])

    def test_score_is_the_sum_of_weight_over_k_plus_rank(self):
        (item, score), *_ = reciprocal_rank_fusion([["x"], ["y", "x"]], [1.0, 2.0], k=10)

        self.assertEqual(item, "x")
        self.assertAlmostEqual(score, 1 / 11 + 2 / 12)

    def test_weights_shift_the_order(self):
        rankings = [["a", "b"], ["b", "a"]]

        favouring_first = reciprocal_rank_fusion(rankings, [3.0, 1.0], k=60)
        favouring_second = reciprocal_rank_fusion(rankings, [1.0, 3.0], k=60)

        self.assertEqual(favouring_first[0][0], "a")
        self.assertEqual(favouring_second[0][0], "b")

    def test_a_zero_weight_ignores_that_ranking_and_ties_keep_first_seen_order(self):
        merged = reciprocal_rank_fusion([["a"], ["b"]], [1.0, 0.0], k=60)
        tie = reciprocal_rank_fusion([["a"], ["b"]], [1.0, 1.0], k=60)

        self.assertEqual(merged[0][0], "a")
        self.assertEqual(merged[1][1], 0.0)
        self.assertEqual([item for item, _ in tie], ["a", "b"])

    def test_empty_input_gives_nothing(self):
        self.assertEqual(reciprocal_rank_fusion([[], []], [1.0, 1.0], k=60), [])


class TestKeywordScoring(unittest.TestCase):
    def test_terms_are_lowercase_words_without_duplicates(self):
        self.assertEqual(
            query_terms("Where is Zava's ZAVA plan, plan B-12?"),
            ["where", "is", "zava", "s", "plan", "b", "12"],
        )
        self.assertEqual(query_terms("?!"), [])

    def test_passages_with_rarer_matching_words_score_higher(self):
        texts = [
            "the plan covers many things",
            "the plan covers zava balance billing",
            "nothing relevant here",
        ]

        scores = keyword_scores("what does the plan say about balance billing", texts)

        self.assertGreater(scores[1], scores[0])
        self.assertEqual(scores[2], 0.0)

    def test_a_question_made_only_of_common_words_still_matches(self):
        scores = keyword_scores("what is the", ["what is the answer", "unrelated"])

        self.assertGreater(scores[0], 0)
        self.assertEqual(scores[1], 0.0)

    def test_no_texts_gives_no_scores(self):
        self.assertEqual(keyword_scores("anything", []), [])


class TestRetrievalConfig(unittest.TestCase):
    base = {"top_k": 5, "min_score": 0.0}

    def test_new_settings_have_defaults_that_keep_the_old_behaviour(self):
        config = RetrievalConfig.model_validate(self.base)

        self.assertEqual(config.mode, "dense")
        self.assertEqual(config.candidates, 20)
        self.assertEqual(config.fusion, FusionConfig())
        self.assertEqual(config.text_search_config, "english")

    def test_invalid_values_are_rejected(self):
        for extra in (
            {"mode": "semantic"},
            {"candidates": 0},
            {"text_search_config": "english'; drop table chunks; --"},
            {"fusion": {"rrf_k": 0}},
            {"fusion": {"dense_weight": 0, "lexical_weight": 0}},
            {"fusion": {"method": "weighted"}},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValidationError):
                RetrievalConfig.model_validate({**self.base, **extra})


if __name__ == "__main__":
    unittest.main()
