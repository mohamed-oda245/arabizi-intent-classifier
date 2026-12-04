import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from intentclf import NaiveBayes, SoftmaxRegression, KeywordBaseline, load_tsv, script_of, evaluate  # noqa: E402
from intentclf.model import features, normalize  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "..", "data")
TRAIN = load_tsv(os.path.join(D, "train.tsv"))
TEST = load_tsv(os.path.join(D, "test.tsv"))


class TestFeatures(unittest.TestCase):
    def test_normalize_arabic_variants(self):
        self.assertEqual(normalize("أحجز  ميعاد؟"), normalize("احجز ميعاد"))

    def test_char_ngrams_bounded_by_word(self):
        f = features("bokra")
        self.assertIn("<bo", f)
        self.assertIn("ra>", f)

    def test_script_detection(self):
        self.assertEqual(script_of("بكام الفينير"), "ar")
        self.assertEqual(script_of("3ayez a7gez mo3ad"), "franco")
        self.assertEqual(script_of("how much is whitening"), "en")


class TestData(unittest.TestCase):
    def test_no_test_text_appears_in_train(self):
        train_texts = {normalize(t) for t, _ in TRAIN}
        leaked = [t for t, _ in TEST if normalize(t) in train_texts]
        self.assertEqual(leaked, [])

    def test_all_intents_in_both_splits(self):
        self.assertEqual({y for _, y in TRAIN}, {y for _, y in TEST})


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = evaluate(NaiveBayes().fit(TRAIN), TEST)
        cls.lr = evaluate(SoftmaxRegression().fit(TRAIN), TEST)
        cls.kw = evaluate(KeywordBaseline().fit(TRAIN), TEST)

    def test_quality_floor(self):
        self.assertGreaterEqual(self.nb["accuracy"], 0.85)
        self.assertGreaterEqual(self.lr["accuracy"], 0.90)

    def test_beats_keyword_baseline(self):
        self.assertGreater(self.lr["accuracy"], self.kw["accuracy"] + 0.15)

    def test_franco_works_for_learned_models_not_for_keywords(self):
        self.assertGreaterEqual(self.lr["by_script"]["franco"][2], 0.85)
        self.assertLess(self.kw["by_script"]["franco"][2], 0.5)

    def test_deterministic(self):
        a = SoftmaxRegression(seed=1).fit(TRAIN)
        b = SoftmaxRegression(seed=1).fit(TRAIN)
        for t, _ in TEST[:15]:
            self.assertEqual(a.proba(t), b.proba(t))

    def test_probabilities_sum_to_one(self):
        m = SoftmaxRegression().fit(TRAIN)
        self.assertAlmostEqual(sum(m.proba("bekam el fineer").values()), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
