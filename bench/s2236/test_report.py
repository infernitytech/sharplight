#!/usr/bin/env python3
"""Tests of bench/s2236/report.py: the faster pass per cell and the best-engine gap rule. usage: python3 bench/s2236/test_report.py"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report  # noqa: E402

SL = ("[N={n}] prefill {n} tok: best 1 ms = 1.0 tok/s | per run: prefill {pp:.1f} ± 0.0 tok/s of 3,"
      " decode {tg:.2f} ± 0.00 tok/s of 3 (1.00)\n")


def write_pass(root, name, sharplight, mlx):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, f"sharplight-metal_{name}.txt"), "w") as f:
        f.write("# abc1234 sharplight\n")
        for n, (pp, tg) in sharplight.items():
            f.write(SL.format(n=n, pp=pp, tg=tg))
    with open(os.path.join(root, f"mlx-metal_{name}.json"), "w") as f:
        json.dump({"results": {k: {"tok_s_mean": v, "tok_s_sd": 0.0} for k, v in mlx.items()}}, f)
    with open(os.path.join(root, "status.tsv"), "a") as f:
        f.write(f"{name}\tsharplight-metal\tok\t2/2\t\n{name}\tmlx-metal\tok\t2/2\t\n")


class ReportTests(unittest.TestCase):
    def test_every_cell_is_the_faster_pass(self):
        with tempfile.TemporaryDirectory() as d:
            write_pass(os.path.join(d, "pass1"), "qwen17b-mlx-4bit", {0: (10, 100.0), 4096: (4000, 80.0)}, {"tg0": 120.0, "pp4096": 4500.0})
            write_pass(os.path.join(d, "pass2"), "qwen17b-mlx-4bit", {0: (11, 90.0), 4096: (4200, 85.0)}, {"tg0": 110.0, "pp4096": 4600.0})
            data, status, record = report.merge(d)
            sl = data[("qwen17b-mlx-4bit", "sharplight-metal")]
            self.assertNotIn("pp0", sl)  # the depth-0 run's 1-token prefill is no matrix point
            self.assertEqual((sl["tg0"][0], sl["pp4096"][0], sl["tg4096"][0]), (100.0, 4200.0, 85.0))
            mlx = data[("qwen17b-mlx-4bit", "mlx-metal")]
            self.assertEqual((mlx["tg0"][0], mlx["pp4096"][0]), (120.0, 4600.0))
            self.assertEqual(status[("qwen17b-mlx-4bit", "sharplight-metal")][0], "ok")
            taken = {(n, e): t for n, e, _, t in record}
            self.assertEqual(taken[("qwen17b-mlx-4bit", "mlx-metal")], {"pass1": 1, "pass2": 1})

    def test_gap_is_sharplights_best_file_against_the_best_other_engine(self):
        with tempfile.TemporaryDirectory() as d:
            write_pass(os.path.join(d, "pass1"), "qwen17b-mlx-4bit", {0: (10, 100.0), 512: (5000, 99.0)}, {"tg0": 120.0, "pp512": 4000.0})
            data, status, _ = report.merge(d)
            manifest = {"qwen17b-mlx-4bit": {"model": "qwen17b", "family": "q4", "row": "mlx-4bit", "format": "mlx",
                                             "repo": "mlx-community/Qwen3-1.7B-4bit", "file": ""}}
            groups, ctxs = report.collect(data, status, manifest, "qwen17b", "q4", "tg")
            self.assertEqual(ctxs, [0])  # Sharplight's decode rate at 512 is no matrix point: no other engine has it
            (sl, ref), = report.best_cells(groups, ctxs).values()
            self.assertLess(sl[0], report.GAP * ref[0])
            self.assertEqual(report.ratio_cells(groups, ctxs), [[100.0 / 120.0]])
            groups, ctxs = report.collect(data, status, manifest, "qwen17b", "q4", "pp")
            self.assertEqual(report.ratio_cells(groups, ctxs), [[1.25]])


if __name__ == "__main__":
    unittest.main()
