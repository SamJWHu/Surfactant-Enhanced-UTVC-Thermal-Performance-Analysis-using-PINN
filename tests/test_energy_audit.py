"""Check reported signed energy rates against archived and live boundary integrals."""
import csv
from pathlib import Path
import unittest

from utvc import evaluate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ThermalBalanceTest(unittest.TestCase):
    def test_recompute_two_loads_from_original_patch_data(self):
        expected = {"80W": [(1.20, 6.85), (2.14, 6.01)],
                    "150W": [(2.70, 3.34), (0.47, 1.47)]}
        for load, pairs in expected.items():
            folder = EXAMPLES / load / "evaluation"
            audit = read_csv(folder / "boundary_audit.csv")
            metrics = read_csv(folder / "pinn_metrics.csv")
            compare = read_csv(EXAMPLES / f"pinn_11_cases_{load}.csv")
            self.assertEqual(len(metrics), 5)
            self.assertEqual(len(compare), 55)
            for row in metrics:
                with self.subTest(load=load, t=row["time_s"]):
                    sec = float(row["time_s"])
                    patches = [r for r in audit if float(r["time_s"]) == sec]
                    self.assertEqual(len(patches), 8)
                    self.assertTrue(all(r["primary_derivative"] == "AD" for r in patches))
                    power, storage = float(row["Qin_W"]), float(row["Qstorage_W"])
                    bc = power - float(row["Qout_W"]) - storage
                    grad = -sum(float(r["outward_conductive_W"]) for r in patches) - storage
                    self.assertAlmostEqual(float(row["bc_balance_error_W"]), bc)
                    self.assertAlmostEqual(float(row["gradient_balance_error_W"]), grad)
                    self.assertAlmostEqual(float(row["gradient_abs_balance_pct_input"]), abs(grad)*100/power)
                    if sec in (1., 60.):
                        bc_pct, grad_pct = pairs[int(sec == 60.)]
                        self.assertAlmostEqual(abs(bc)*100/power, bc_pct, places=2)
                        self.assertAlmostEqual(abs(grad)*100/power, grad_pct, places=2)
                    derived = evaluate._energy_audit(row, patches)
                    for name, val in derived.items():
                        self.assertAlmostEqual(float(row[name]), val)
                    same_time = [r for r in compare if float(r["time_s"]) == sec]
                    self.assertEqual(len(same_time), 11)
                    for r in same_time:
                        self.assertAlmostEqual(float(r["gradient_balance_error_W"]), grad)
                    for r in patches:
                        self.assertAlmostEqual(float(r["outward_mismatch_W"]),
                                               float(r["outward_conductive_W"]) - float(r["outward_prescribed_W"]))

    def test_patch_errors_cannot_disappear_by_cancellation(self):
        row = dict(time_s=1, Qin_W=80, Qstorage_W=20, Qout_W=60)
        watts = {"cpu": -30, "gpu": -50, "x0": 30, "x1": 30, "y0": 0, "y1": 0, "z0": 0, "z1": 0}
        delta = {"cpu": 8, "y0": -8}
        patches = [dict(time_s=1, patch=k, outward_prescribed_W=w,
                        outward_conductive_W=w + delta.get(k, 0)) for k, w in watts.items()]
        summary = evaluate._energy_audit(row, patches)
        self.assertEqual(summary["gradient_balance_error_W"], 0)
        self.assertEqual(summary["gradient_Qin_W"], 72)
        self.assertEqual(summary["gradient_Qout_W"], 52)
        self.assertEqual(summary["sum_abs_patch_mismatch_W"], 16)
        for invalid in (patches[:-1], patches + [patches[0]],
                        [dict(patches[0], time_s=60), *patches[1:]],
                        [dict(patches[0], outward_conductive_W=float("nan")), *patches[1:]]):
            with self.assertRaises(ValueError):
                evaluate._energy_audit(row, invalid)

    def test_live_archived_weights_reproduce_report(self):
        from utvc.train import restore
        for load in ("80W", "150W"):
            folder = EXAMPLES / load
            cfg, model, _ = restore(folder)
            faces = evaluate._faces(cfg)
            vol = evaluate._integration([(0., 1.)] * 3, 11)
            for row in read_csv(folder / "evaluation" / "pinn_metrics.csv")[::4]:
                sec = float(row["time_s"])
                actual = evaluate._balance(model, cfg, sec, faces, vol)
                for key in ("bc_abs_balance_pct_input", "gradient_abs_balance_pct_input"):
                    self.assertAlmostEqual(actual[key], float(row[key]), delta=.02)
