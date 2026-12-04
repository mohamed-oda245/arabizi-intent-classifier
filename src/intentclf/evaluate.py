import os
import sys
from .model import NaiveBayes, SoftmaxRegression, KeywordBaseline, load_tsv, evaluate

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def main():
    train = load_tsv(os.path.join(ROOT, "data", "train.tsv"))
    test = load_tsv(os.path.join(ROOT, "data", "test.tsv"))
    print(f"train={len(train)} test={len(test)} (hand-written, held out, see README)\n")
    models = [("keyword baseline", KeywordBaseline()), ("naive bayes", NaiveBayes()), ("softmax regression", SoftmaxRegression())]
    for name, m in models:
        r = evaluate(m.fit(train), test)
        scripts = "  ".join(f"{s}: {c}/{n}" for s, (c, n, _) in r["by_script"].items())
        print(f"{name:20s} accuracy {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}   {scripts}")
        if "-v" in sys.argv:
            print("  rows=true, cols=pred", r["labels"])
            for l in r["labels"]:
                print("  ", f"{l:8s}", [r["confusion"][l][o] for o in r["labels"]])
    if "-m" in sys.argv:
        for name, m in models[1:]:
            m.fit(train)
            for text, y in test:
                if m.predict(text) != y:
                    print(f"MISS [{name}] true={y} pred={m.predict(text)}: {text}")


if __name__ == "__main__":
    main()
