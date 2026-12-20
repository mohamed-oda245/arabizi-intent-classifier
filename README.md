# Arabizi Intent Classifier

[![tests](https://github.com/mohamed-oda245/arabizi-intent-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamed-oda245/arabizi-intent-classifier/actions/workflows/tests.yml)

A small text classifier, written from scratch in plain Python with no dependencies, that sorts clinic WhatsApp messages into six intents: `price`, `booking`, `human`, `urgent`, `hours`, `other`. It reads Egyptian Arabic, English and Franco-Arabic (Arabic typed in Latin letters and digits, like "3ayez a7gez mo3ad bokra").

It exists to answer one question: do you need a hand-written Franco dictionary, or can a model learn Franco from a few examples? On this small set, a model does better than keyword rules.

> **Small and synthetic.** 144 training and 54 test messages, all written by the author for this repo. No real patient messages. The test set was written after the training set by the same person, so scores are likely optimistic against real traffic. It is a baseline and a method, not a benchmark result.

## Results (held-out test set, one run, no tuning on the test set)

| Model | Accuracy | Macro-F1 | Arabic | Franco | English |
|---|---|---|---|---|---|
| Keyword rules (Arabic + English words only, written by the author) | 0.667 | 0.697 | 15/18 | 5/19 | 16/17 |
| Multinomial Naive Bayes | 0.907 | 0.904 | 17/18 | 17/19 | 15/17 |
| Softmax regression | 0.963 | 0.962 | 17/18 | 19/19 | 16/17 |

Read this carefully:
- The keyword baseline has no Franco words on purpose. It shows what a rule bot without a Franco list does, not the best possible rules. A rule bot with a Franco list would score higher, and that is the approach the live demo in [the5vs-clinic-whatsapp-demo](https://github.com/mohamed-oda245/the5vs-clinic-whatsapp-demo) uses.
- With 54 test messages, one message is about 2 points. The gap between Naive Bayes and softmax is 3 messages.
- The script labels (Arabic, Franco, English) come from a simple heuristic in `script_of`, so a few messages may be bucketed wrongly.
- The weakest intent is `other` (thanks, greetings, goodbyes), for example "يومك سعيد" and "have a nice day" are misread as `hours` and `booking`.

## How it works

- Features: character n-grams (2 to 4) inside each word, after light Arabic normalisation (alef variants, ya, ta marbuta, diacritics, Arabic punctuation). Character n-grams need no tokenizer per script, so Franco spellings like "a7gez" and "a7gezly" share features.
- `NaiveBayes`: multinomial, Laplace smoothing.
- `SoftmaxRegression`: multinomial logistic regression, L2 penalty, SGD, sublinear term frequency, seeded so runs repeat.
- `KeywordBaseline`: first-match keyword rules.

## Run it

```bash
python -m unittest discover -s tests -t tests  # 10 tests
cd src && python -m intentclf                 # table above
cd src && python -m intentclf -v -m           # confusion matrices and every miss
```

Python 3.9 or newer. Nothing to install.

## Tests

10 tests: normalisation, n-gram features, script detection, no test message appears in the training file, every intent is in both splits, quality floors (softmax accuracy at least 0.90, Naive Bayes at least 0.85), the learned model beats the keyword baseline by 15 points, Franco accuracy is at least 0.85 for the learned model, determinism with a fixed seed, and probabilities sum to 1. The quality floors are regression guards on this small set, not claims about real-world accuracy.

Writing the tests found one real bug: the Arabic question mark (؟) was not being stripped, so "ميعاد؟" and "ميعاد" produced different features. It is fixed and covered by a test.

## What this is not

- Not trained or evaluated on real messages.
- Not used in the live demo. The demo bot uses rules.
- Not a general Arabic dialect model. Six intents, one domain (dental clinics), Egyptian dialect only.

## Next steps worth doing

Collect real, consented messages, write a larger test set by someone other than the training author, and report confidence intervals.
