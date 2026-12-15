import unittest
from cta_rank import CONDITIONS, plan, screen, select, evaluate, inspection_delta


def constant(x):
    return dict.fromkeys(CONDITIONS, x)


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(zip(CONDITIONS, range(10)))
        self.jobs = plan(self.ref)

    def test_budget(self):
        self.assertEqual([len(v) for v in self.jobs.values()], [10, 10])
        self.assertEqual([len(v) for v in plan(self.ref, 10).values()], [45, 120])

    def test_pair_sum_and_additive_projection(self):
        gains = {p: constant(sum(self.ref[c] for c in p.split("_")))
                 for p in self.jobs["pairs"]}
        raw = screen(self.ref, gains)
        self.assertEqual(next(iter(raw)), "defocus_jpeg_contrast")
        self.assertEqual(max(raw.values()), 18)
        self.assertEqual(raw, screen(self.ref, gains, "additive_worst"))
        gains["defocus_jpeg"]["blur"] = -100
        self.assertEqual(screen(self.ref, gains)["defocus_jpeg_contrast"], -87)

    def test_direct(self):
        rows = {k: constant(20) for k in self.jobs["triplets"]}
        self.assertEqual(set(screen(self.ref, rows, "direct_gain").values()), {11})

    def test_reject_holdout_and_missing_rows(self):
        with self.assertRaises(ValueError):
            select({"a": dict(self.ref, test=99), "b": self.ref, "c": self.ref})
        with self.assertRaises(ValueError):
            screen(self.ref, {})

    def test_rank_and_mean(self):
        scores = {"a": dict(constant(1), blur=90), "b": constant(2), "c": constant(0)}
        self.assertEqual(select(scores), "a")
        self.assertEqual(select(scores, "rank"), "b")
        self.assertEqual(select(dict.fromkeys("cba", self.ref), "rank"), "a")

    def test_losses(self):
        report = evaluate(["a", "b", "c"], "a", dict(a=1, b=3, c=2, d=7))
        self.assertEqual(report["regret_in_supplied_pool"], 4)
        self.assertEqual(report["selection_loss"], 2)
        self.assertEqual(inspection_delta(5, 1, 1, 3, 100, 2), 0)
