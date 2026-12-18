# Sentiment Analysis with Naive Bayes

Classifies reviews as **positive** or **negative** using a **Multinomial Naive Bayes classifier implemented from scratch in pure Python** — priors, likelihoods, Laplace smoothing, tokenisation and stemming are all written by hand, with no ML libraries.

## What it does

- Trains on 80 labelled reviews (`data/reviews.csv`) covering movies, food, products, apps, hotels and courses
- Tokenises text, removes stopwords and applies a small suffix stemmer (`loved`/`loving` → `lov`)
- Uses log-probabilities to avoid numerical underflow
- Returns a prediction with class probabilities
- Evaluates on a held-out test set (every 4th review)

## Results

**90% accuracy** on the held-out test set of 20 reviews.

```
Text: I loved the movie, it was beautiful and fun
Prediction: positive  Probabilities: {'positive': 0.94, 'negative': 0.06}

Text: The service was slow and the food was terrible
Prediction: negative  Probabilities: {'positive': 0.017, 'negative': 0.983}
```

## How to run

No dependencies — Python 3.10+ only.

```bash
python main.py
python main.py "the food was amazing and the staff were kind"
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```
├── src/naive_bayes.py  # tokeniser, stemmer, Naive Bayes classifier
├── main.py             # training, evaluation and CLI
├── data/reviews.csv    # labelled review dataset
└── tests/              # unit tests
```

## Concepts used

Bayes' theorem · Laplace smoothing · log-probabilities · text preprocessing · stemming · train/test evaluation

## Future improvements

- Train on a larger public dataset (IMDb / Amazon reviews)
- Add negation handling ("not good")
- Compare with logistic regression

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
