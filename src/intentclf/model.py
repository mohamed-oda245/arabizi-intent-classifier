import math
import re
import random
from collections import Counter, defaultdict

_AR_DIAC = re.compile(r"[\u064B-\u0652\u0640]")
_AR_RE = re.compile(r"[\u0600-\u06FF]")


def normalize(text):
    t = text.lower()
    t = _AR_DIAC.sub("", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[\u060C\u061B\u061F\u066A-\u066D]", " ", t)
    t = re.sub(r"[^\w\u0600-\u06FF ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def features(text, n_range=(2, 4)):
    """Character n-grams inside word boundaries. Works for any script, so Franco needs no special case."""
    feats = Counter()
    for word in normalize(text).split():
        w = f"<{word}>"
        for n in range(n_range[0], n_range[1] + 1):
            for i in range(len(w) - n + 1):
                feats[w[i:i + n]] += 1
    return feats


FRANCO_HINT = set("""ana 3ayez 3ayza ma7tag momken kam bekam el fi feen ento ahlan shokran tamam
 a7gez a7gezly mo3ad kashf tandeef tabyeed bokra naharda akalem kalemony 7ad doctor 3eyada tagamo3
 khalli yetesel beya at2alem howa far3 betesh betoa22folo etc sabah salam yomak gedan kedah rabena ma3""".split())


def script_of(text):
    """ar if it has Arabic letters; franco if Latin with digit-letters or common Franco words; else en."""
    if _AR_RE.search(text):
        return "ar"
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if any(re.search(r"[a-z][2-9]|[2-9][a-z]", t) for t in toks) or any(t in FRANCO_HINT for t in toks):
        return "franco"
    return "en"


def load_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and "\t" in line:
                label, text = line.split("\t", 1)
                rows.append((text, label))
    return rows


class NaiveBayes:
    """Multinomial Naive Bayes with Laplace smoothing on character n-gram counts."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def fit(self, rows):
        self.labels = sorted({y for _, y in rows})
        self.vocab = set()
        counts = {y: Counter() for y in self.labels}
        docs = Counter()
        for text, y in rows:
            f = features(text)
            counts[y].update(f)
            self.vocab.update(f)
            docs[y] += 1
        V = len(self.vocab)
        self.prior = {y: math.log(docs[y] / len(rows)) for y in self.labels}
        self.loglik = {}
        self.default = {}
        for y in self.labels:
            total = sum(counts[y].values()) + self.alpha * V
            self.loglik[y] = {g: math.log((c + self.alpha) / total) for g, c in counts[y].items()}
            self.default[y] = math.log(self.alpha / total)
        return self

    def scores(self, text):
        f = features(text)
        out = {}
        for y in self.labels:
            s = self.prior[y]
            ll = self.loglik[y]
            d = self.default[y]
            for g, c in f.items():
                if g in self.vocab:
                    s += c * ll.get(g, d)
            out[y] = s
        return out

    def predict(self, text):
        s = self.scores(text)
        return max(self.labels, key=lambda y: (s[y], y))


class SoftmaxRegression:
    """Multinomial logistic regression, L2 penalty, plain SGD, sublinear tf. Seeded, so runs repeat."""

    def __init__(self, epochs=40, lr=0.5, l2=1e-4, seed=0):
        self.epochs, self.lr, self.l2, self.seed = epochs, lr, l2, seed

    @staticmethod
    def _vec(text):
        f = features(text)
        v = {g: 1.0 + math.log(c) for g, c in f.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def fit(self, rows):
        rng = random.Random(self.seed)
        self.labels = sorted({y for _, y in rows})
        self.w = {y: defaultdict(float) for y in self.labels}
        self.b = {y: 0.0 for y in self.labels}
        data = [(self._vec(t), y) for t, y in rows]
        for ep in range(self.epochs):
            rng.shuffle(data)
            lr = self.lr / (1 + 0.1 * ep)
            for v, y in data:
                p = self._softmax(v)
                for k in self.labels:
                    g = p[k] - (1.0 if k == y else 0.0)
                    wk = self.w[k]
                    for gram, x in v.items():
                        wk[gram] -= lr * (g * x + self.l2 * wk[gram])
                    self.b[k] -= lr * g
        return self

    def _softmax(self, v):
        z = {k: self.b[k] + sum(self.w[k].get(g, 0.0) * x for g, x in v.items()) for k in self.labels}
        m = max(z.values())
        e = {k: math.exp(s - m) for k, s in z.items()}
        t = sum(e.values())
        return {k: e[k] / t for k in self.labels}

    def proba(self, text):
        return self._softmax(self._vec(text))

    def predict(self, text):
        p = self.proba(text)
        return max(self.labels, key=lambda k: (p[k], k))


class KeywordBaseline:
    """What a hand-written rule bot does: Arabic and English keywords only, no Franco words. First match wins."""

    RULES = [
        ("urgent", ["بيوجع", "ورم", "نزيف", "وجع", "pain", "swollen", "bleeding", "emergency", "hurts"]),
        ("human", ["حد من", "موظف", "الدكتور", "مدير", "بشري", "human", "person", "doctor", "manager", "call me", "staff"]),
        ("price", ["بكام", "سعر", "أسعار", "اسعار", "كام", "تكلفه", "تكلفة", "price", "cost", "how much", "fee", "charge"]),
        ("booking", ["احجز", "أحجز", "ميعاد", "حجز", "book", "appointment", "slot", "schedule", "reserve"]),
        ("hours", ["فين", "تفتح", "مواعيد", "العنوان", "فرع", "فروع", "where", "open", "hours", "address", "branch", "close"]),
    ]

    def fit(self, rows):
        return self

    def predict(self, text):
        t = text.lower()
        for label, kws in self.RULES:
            if any(k in t for k in kws):
                return label
        return "other"


def evaluate(model, rows):
    """Return accuracy, macro-F1, per-script accuracy and a confusion table."""
    labels = sorted({y for _, y in rows} | {model.predict(t) for t, _ in rows})
    conf = {a: {b: 0 for b in labels} for a in labels}
    by_script = defaultdict(lambda: [0, 0])
    for text, y in rows:
        p = model.predict(text)
        conf[y][p] += 1
        s = script_of(text)
        by_script[s][1] += 1
        by_script[s][0] += int(p == y)
    correct = sum(conf[l][l] for l in labels)
    f1s = []
    for l in labels:
        tp = conf[l][l]
        fp = sum(conf[o][l] for o in labels if o != l)
        fn = sum(conf[l][o] for o in labels if o != l)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {
        "n": len(rows),
        "accuracy": correct / len(rows),
        "macro_f1": sum(f1s) / len(f1s),
        "by_script": {s: (c, n, c / n) for s, (c, n) in sorted(by_script.items())},
        "confusion": conf,
        "labels": labels,
    }
