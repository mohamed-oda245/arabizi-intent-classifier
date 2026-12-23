import math
import os
import sys

from .model import NaiveBayes, SoftmaxRegression, KeywordBaseline, load_tsv, evaluate

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k correct out of n. Chosen over the normal approximation
    because n is 54 here and the normal interval can run past 1.0 on that few messages."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(right_a, right_b):
    """Two-sided exact McNemar test on two aligned lists of booleans.

    Counts only the messages where the two models disagree, which is the honest way to ask
    "is this gap real" on a small shared test set. Returns (a right/b wrong, b right/a wrong, p).
    """
    b = sum(1 for x, y in zip(right_a, right_b) if x and not y)
    c = sum(1 for x, y in zip(right_a, right_b) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def main():
    train = load_tsv(os.path.join(ROOT, "data", "train.tsv"))
    test = load_tsv(os.path.join(ROOT, "data", "test.tsv"))
    print(f"train={len(train)} test={len(test)} (hand-written, held out, see README)\n")
    models = [("keyword baseline", KeywordBaseline()), ("naive bayes", NaiveBayes()), ("softmax regression", SoftmaxRegression())]
    fitted = [(name, m.fit(train)) for name, m in models]
    correct = {}
    for name, m in fitted:
        r = evaluate(m, test)
        k = sum(1 for text, y in test if m.predict(text) == y)
        lo, hi = wilson(k, r["n"])
        correct[name] = [m.predict(text) == y for text, y in test]
        scripts = "  ".join(f"{s}: {c}/{n}" for s, (c, n, _) in r["by_script"].items())
        print(f"{name:20s} accuracy {r['accuracy']:.3f} [{lo:.3f}, {hi:.3f}]  macro-F1 {r['macro_f1']:.3f}   {scripts}")
        if "-v" in sys.argv:
            print("  rows=true, cols=pred", r["labels"])
            for l in r["labels"]:
                print("  ", f"{l:8s}", [r["confusion"][l][o] for o in r["labels"]])
    print("\n95% intervals are Wilson score intervals on the 54 test messages.\n")
    print("Paired comparison, exact McNemar on the messages where two models disagree:")
    names = [n for n, _ in fitted]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            a_only, b_only, p = mcnemar_exact(correct[a], correct[b])
            verdict = "not separable on this set" if p >= 0.05 else "gap holds on this set"
            shown = "<0.001" if p < 0.001 else f"{p:.3f}"
            print(f"  {a} vs {b}: {a} alone right {a_only}, {b} alone right {b_only}, p={shown} ({verdict})")
    if "-m" in sys.argv:
        for name, m in fitted[1:]:
            for text, y in test:
                if m.predict(text) != y:
                    print(f"MISS [{name}] true={y} pred={m.predict(text)}: {text}")


if __name__ == "__main__":
    main()
