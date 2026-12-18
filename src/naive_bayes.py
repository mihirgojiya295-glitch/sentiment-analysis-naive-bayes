"""Sentiment analysis with a Multinomial Naive Bayes classifier.

Implemented from scratch in pure Python (no ML libraries) so the maths —
priors, likelihoods and Laplace smoothing — is fully visible.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

TOKEN_PATTERN = re.compile(r"[a-z']+")
STOPWORDS = {
    "the", "a", "an", "is", "it", "this", "that", "i", "was", "were",
    "and", "of", "to", "in", "for", "on", "with", "very", "so",
}


def _stem(word: str) -> str:
    """Very small suffix stemmer so 'loved' and 'loving' share a token."""
    for suffix in ("ingly", "edly", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [
        _stem(t)
        for t in TOKEN_PATTERN.findall(text.lower())
        if t not in STOPWORDS
    ]


class NaiveBayesSentiment:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha  # Laplace smoothing strength
        self.class_counts: Counter = Counter()
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        self.vocabulary: set[str] = set()

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayesSentiment":
        for text, label in zip(texts, labels):
            self.class_counts[label] += 1
            for token in tokenize(text):
                self.word_counts[label][token] += 1
                self.vocabulary.add(token)
        return self

    def _log_probability(self, text: str, label: str) -> float:
        total_docs = sum(self.class_counts.values())
        log_prob = math.log(self.class_counts[label] / total_docs)
        total_words = sum(self.word_counts[label].values())
        denominator = total_words + self.alpha * len(self.vocabulary)
        for token in tokenize(text):
            if token not in self.vocabulary:
                continue  # unseen words carry no signal for either class
            count = self.word_counts[label][token]
            log_prob += math.log((count + self.alpha) / denominator)
        return log_prob

    def predict(self, text: str) -> str:
        return max(self.class_counts, key=lambda label: self._log_probability(text, label))

    def predict_proba(self, text: str) -> dict[str, float]:
        log_probs = {label: self._log_probability(text, label) for label in self.class_counts}
        peak = max(log_probs.values())
        exp = {label: math.exp(lp - peak) for label, lp in log_probs.items()}
        total = sum(exp.values())
        return {label: round(value / total, 3) for label, value in exp.items()}


def evaluate(model: NaiveBayesSentiment, texts: list[str], labels: list[str]) -> dict:
    correct = sum(model.predict(t) == label for t, label in zip(texts, labels))
    return {"accuracy": round(correct / len(labels), 3), "samples": len(labels)}
