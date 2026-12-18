"""Train the sentiment classifier and optionally classify your own text.

Examples:
    python main.py
    python main.py "the food was amazing and the staff were kind"
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from naive_bayes import NaiveBayesSentiment, evaluate  # noqa: E402


def load_data() -> tuple[list[str], list[str]]:
    path = Path(__file__).parent / "data" / "reviews.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def main() -> None:
    texts, labels = load_data()
    # Deterministic split: every 4th sample is held out for testing.
    test_idx = [i for i in range(len(texts)) if i % 4 == 0]
    train_idx = [i for i in range(len(texts)) if i % 4 != 0]

    model = NaiveBayesSentiment().fit(
        [texts[i] for i in train_idx], [labels[i] for i in train_idx]
    )
    metrics = evaluate(model, [texts[i] for i in test_idx], [labels[i] for i in test_idx])
    print(f"Held-out test accuracy: {metrics['accuracy']:.1%} on {metrics['samples']} reviews")

    samples = sys.argv[1:] or [
        "I loved the movie, it was beautiful and fun",
        "The service was slow and the food was terrible",
        "Great quality and fast delivery, very happy",
    ]
    for sample in samples:
        print(f"\nText: {sample}")
        print(f"Prediction: {model.predict(sample)}  Probabilities: {model.predict_proba(sample)}")


if __name__ == "__main__":
    main()
