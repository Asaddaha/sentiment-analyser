"""Tests for the lexicon sentiment analyser (unittest — also runs under pytest)."""

import unittest

from main import analyse, analyse_many, classify, score_text, tokenize


class TestSentiment(unittest.TestCase):
    def test_positive_text(self):
        self.assertEqual(classify("This is amazing and helpful"), "positive")

    def test_negative_text(self):
        self.assertEqual(classify("Slow, broken and terrible"), "negative")

    def test_neutral_text(self):
        self.assertEqual(classify("The meeting is at five"), "neutral")
        self.assertEqual(score_text("The meeting is at five"), 0)

    def test_negation_flips_positive(self):
        self.assertEqual(classify("not good"), "negative")

    def test_negation_flips_negative(self):
        self.assertEqual(classify("not bad"), "positive")

    def test_tokenize_lowercases_and_keeps_apostrophes(self):
        self.assertEqual(tokenize("Don't CRASH!"), ["don't", "crash"])

    def test_analyse_reports_driving_words(self):
        result = analyse("Great work, thanks!")
        self.assertEqual(result["label"], "positive")
        self.assertIn("great", result["words"])
        self.assertIn("thanks", result["words"])

    def test_analyse_many_labels_each(self):
        labels = [r["label"] for r in analyse_many(["love it", "hate it", "ok"])]
        self.assertEqual(labels, ["positive", "negative", "neutral"])


if __name__ == "__main__":
    unittest.main()
