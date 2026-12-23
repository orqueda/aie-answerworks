"""Retrieval-augmented /ask: grounded prompt, citations, streaming, scoping, nothing stored."""

import unittest

from tests.helpers import sse_frames
from tests.rag_helpers import PENGUINS, VOLCANOES, RagTestCase

QUESTION = "where do penguins live"


class TestRagAsk(RagTestCase):
    def ask(self, user, **body):
        return self.client.post(
            "/ask", json={"question": QUESTION, **body}, headers=self.as_user(user)
        )

    def test_a_plain_question_is_not_grounded(self):
        self.upload(self.alice, "penguins.txt", PENGUINS)

        response = self.ask(self.alice)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["citations"], [])
        _, messages = self.provider.calls[-1]
        self.assertEqual(messages[-1].content, QUESTION)

    def test_passages_are_put_in_front_of_the_question_and_returned_as_citations(self):
        self.upload(self.alice, "penguins.txt", PENGUINS)

        response = self.ask(self.alice, use_rag=True)

        self.assertEqual(response.status_code, 200, response.text)
        _, messages = self.provider.calls[-1]
        self.assertIn("Excerpts:", messages[-1].content)
        self.assertIn("Penguins live in Antarctica", messages[-1].content)
        citations = response.json()["citations"]
        self.assertEqual(citations[0]["filename"], "penguins.txt")
        self.assertEqual(citations[0]["matched_by"], ["dense"])

    def test_nothing_is_stored(self):
        self.upload(self.alice, "penguins.txt", PENGUINS)

        self.ask(self.alice, use_rag=True)

        self.assertEqual(self.conversation_ids(self.alice), [])

    def test_retrieval_options_are_honoured(self):
        self.upload(self.alice, "penguins.txt", PENGUINS)
        self.upload(self.alice, "volcanoes.txt", VOLCANOES)

        lexical = self.ask(self.alice, use_rag=True, retrieval_mode="lexical")

        self.assertEqual(lexical.status_code, 200, lexical.text)
        self.assertEqual(lexical.json()["citations"][0]["matched_by"], ["lexical"])

    def test_without_matching_passages_the_question_is_sent_as_it_is(self):
        response = self.ask(self.alice, use_rag=True)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["citations"], [])
        _, messages = self.provider.calls[-1]
        self.assertEqual(messages[-1].content, QUESTION)

    def test_only_documents_the_user_can_read_are_used(self):
        self.upload(self.bob, "penguins.txt", PENGUINS)

        response = self.ask(self.alice, use_rag=True)

        self.assertEqual(response.json()["citations"], [])

    def test_streaming_done_event_carries_the_citations(self):
        self.upload(self.alice, "penguins.txt", PENGUINS)

        response = self.ask(self.alice, use_rag=True, stream=True)

        self.assertEqual(response.status_code, 200)
        done = dict(sse_frames(response.text))["done"]
        self.assertEqual(done["citations"][0]["filename"], "penguins.txt")

    def test_a_streamed_question_without_rag_has_no_citations(self):
        response = self.ask(self.alice, stream=True)

        self.assertEqual(dict(sse_frames(response.text))["done"]["citations"], [])

    def test_unknown_or_unavailable_embedding_is_reported_before_the_model_runs(self):
        calls = len(self.provider.calls)

        unknown = self.ask(self.alice, use_rag=True, embedding="nope")
        offline = self.ask(self.alice, use_rag=True, embedding="offline")

        self.assertEqual((unknown.status_code, offline.status_code), (422, 503))
        self.assertEqual(len(self.provider.calls), calls)


if __name__ == "__main__":
    unittest.main()
