import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from naive_bayes import NaiveBayesSentiment, tokenize  # noqa: E402


class TestNaiveBayes(unittest.TestCase):
    def setUp(self):
        self.model = NaiveBayesSentiment().fit(
            ["great fun amazing", "lovely and beautiful", "terrible boring awful",
             "bad and disappointing"],
            ["positive", "positive", "negative", "negative"],
        )

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("The movie was great!"), ["movie", "great"])

    def test_predicts_positive_and_negative(self):
        self.assertEqual(self.model.predict("amazing and fun"), "positive")
        self.assertEqual(self.model.predict("awful and boring"), "negative")

    def test_probabilities_sum_to_one(self):
        probs = self.model.predict_proba("great")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
