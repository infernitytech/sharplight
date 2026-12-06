#!/usr/bin/env python3
"""Unit tests of the #1491 matrix tools (numpy only, no models): gate, timing, best_pass, report. python3 bench/s1491/test_s1491.py"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="s1491-test-")
os.environ["SHARPLIGHT_ONNX_MODELS"] = TMP
sys.path.insert(0, HERE)
import best_pass  # noqa: E402
import common  # noqa: E402
import report  # noqa: E402

HEAD = "model\tprecision\tengine\tbatch\tstatus\timages_per_s\tmedian_ms\tp90_ms\tnote\n"


def status(d, rows):
    os.makedirs(os.path.join(d, "cells"), exist_ok=True)
    with open(os.path.join(d, "status.tsv"), "w") as f:
        f.write(HEAD + "".join("\t".join(map(str, r)) + "\n" for r in rows))


class Gate(unittest.TestCase):
    def setUp(self):
        os.makedirs(common.REF, exist_ok=True)
        rng = np.random.default_rng(1)
        self.ref = rng.normal(size=(8, 1000)).astype(np.float32)
        self.ref.tofile(common.reference_path("vit-b16", 8))
        with open(common.QUALITY, "w") as f:
            json.dump({"vit-b16-int8-dyn.b8": {"cosMin": 0.80, "top1": 0.75}}, f)

    def test_identical_output_passes_every_precision(self):
        for p in common.PRECISIONS:
            g = common.gate("vit-b16", p, 8, self.ref)
            self.assertTrue(g["gateOk"], p)
            self.assertEqual(1.0, g["top1"])

    def test_noise_fails_fp32_but_passes_int8(self):
        noisy = self.ref + 0.05 * np.random.default_rng(2).normal(size=self.ref.shape).astype(np.float32)
        self.assertFalse(common.gate("vit-b16", "fp32", 8, noisy, own=False)["gateOk"])
        self.assertTrue(common.gate("vit-b16", "int8-qdq", 8, noisy, own=False)["gateOk"])

    def test_broken_output_fails_with_a_note(self):
        g = common.gate("vit-b16", "fp16", 8, -self.ref)
        self.assertFalse(g["gateOk"])
        self.assertIn("quality gate: cosine -1.0", g["gateNote"])
        g = common.gate("vit-b16", "fp16", 8, np.full(self.ref.shape, np.nan))
        self.assertEqual("non-finite output", g["gateNote"])
        self.assertIn("output size", common.gate("vit-b16", "fp16", 8, self.ref[:4])["gateNote"])

    def test_int8_bar_is_ort_cpus_own_result_minus_the_margin(self):
        self.assertEqual((0.74, 0.69), common.thresholds("vit-b16", "int8-dyn", 8))
        self.assertEqual((0.95, 0.85), common.thresholds("vit-b16", "int8-dyn", 8, own=False))
        self.assertEqual((0.9999, 1.0), common.thresholds("vit-b16", "fp32", 8))

    def test_timing_median_p90_and_rate(self):
        t = common.timing([5.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0], 8)
        self.assertEqual(5.5, t["medMs"])
        self.assertEqual(9.0, t["p90Ms"])
        self.assertEqual(round(8000 / 5.5, 2), t["imagesPerS"])
        self.assertEqual(10, t["runs"])


class BestPass(unittest.TestCase):
    def test_picks_the_pass_with_more_passing_cells_then_the_higher_geomean(self):
        root = tempfile.mkdtemp(dir=TMP)
        p1, p2, out = (os.path.join(root, x, "host") for x in ("pass1", "pass2", "out"))
        status(p1, [["m", "fp32", "a", 1, "ok", 100, 10, 11, ""], ["m", "fp32", "a", 8, "ok", 400, 20, 21, ""],
                    ["m", "fp32", "b", 1, "ok", 100, 10, 11, ""], ["m", "fp32", "b", 8, "failed", 999, 1, 1, "gate"]])
        status(p2, [["m", "fp32", "a", 1, "ok", 110, 9, 10, ""], ["m", "fp32", "a", 8, "ok", 410, 19, 20, ""],
                    ["m", "fp32", "b", 1, "ok", 90, 11, 12, ""], ["m", "fp32", "b", 8, "ok", 300, 26, 27, ""]])
        status(out, [["m", "fp16", "a", 1, "ok", 50, 20, 21, ""]])
        with open(os.path.join(p2, "cells", "a_m-fp32_b1.json"), "w") as f:
            f.write("{}")
        chosen = best_pass.merge(out, [p1, p2])
        self.assertEqual(p2, chosen[("m", "fp32", "a")][0])
        self.assertEqual(p2, chosen[("m", "fp32", "b")][0])  # 2 passing cells beat 1
        with open(os.path.join(out, "status.tsv")) as f:
            lines = f.read().splitlines()
        self.assertIn("m\tfp16\ta\t1\tok\t50\t20\t21\t", lines)  # a row no pass measured stays
        self.assertIn("m\tfp32\ta\t1\tok\t110\t9\t10\t", lines)
        self.assertTrue(os.path.exists(os.path.join(out, "cells", "a_m-fp32_b1.json")))
        with open(os.path.join(out, "passes.tsv")) as f:
            self.assertIn("pass1\tpass2\tchosen", f.readline())


class Report(unittest.TestCase):
    def cells(self):
        d = tempfile.mkdtemp(dir=TMP)
        rows = []
        for e, ips in (("sharplight-cuda", 2000), ("sharplight-vulkan", 1800), ("ort-cuda", 1500), ("ort-trt", 1900),
                       ("tensorrt", 2100), ("sharplight-cpu", 60), ("ort-cpu", 40)):
            for b in common.BATCHES:
                rows.append(["vit-b16", "fp32", e, b, "ok", ips * (1 + b / 32), 1000 * b / ips, 1000 * b / ips * 1.01, ""])
        rows.append(["vit-b16", "fp16", "tensorrt", 8, "failed", 5000, 1.6, 1.7, "quality gate: cosine -0.07 (needs >= 0.999)"])
        rows.append(["vit-b16", "fp16", "sharplight-cuda", 8, "ok", 4000, 2, 2.1, ""])
        rows.append(["vit-b16", "fp16", "ort-cuda", 8, "ok", 3000, 2.7, 2.8, ""])
        status(d, rows)
        return report.load(d)

    def test_tally_counts_device_classes_and_failed_cells_are_never_fastest(self):
        cells = self.cells()
        won, total, gaps = report.tally(cells)
        # fp32: 3 GPU batches lost to TensorRT (2000 < 2100, 0.95x), 3 CPU batches won; fp16 GPU b8 won (TensorRT failed).
        self.assertEqual((4, 7), (won, total))
        self.assertEqual([], gaps)  # 2000 / 2100 = 0.952

    def test_chart_draws_failed_cells_as_crosses_without_a_point(self):
        cells = self.cells()
        report.MODEL_TITLES["vit-b16"] = "ViT-B/16"
        panels = report.chart(cells, "vit-b16", "fp16")
        trt = next(s for s in panels[0]["series"] if s["label"] == "TensorRT")
        self.assertEqual({}, trt["values"])
        self.assertIn("failed quality gate (cosine -0.07)", trt["failed"][8])
        svg = report.sr.svg_line_chart("t", "s", panels, list(common.BATCHES), "batch size", "images/s", report.LEGEND)
        self.assertIn("x TensorRT at 8: failed quality gate", svg)
        self.assertIn('fill="#008a17"', svg)  # TensorRT's colour in the legend
        fp32 = report.sr.svg_line_chart("t", "s", report.chart(cells, "vit-b16", "fp32"), list(common.BATCHES), "batch size",
                                         "images/s", report.LEGEND)
        self.assertIn('stroke-dasharray="7 4"', fp32)  # Sharplight Vulkan dashed
        self.assertEqual(2, fp32.count("font-size=\"13\" font-weight=\"700\""))  # GPU and CPU panels
        self.assertNotIn("http", svg.replace("http://www.w3.org/2000/svg", ""))

    def test_numbers_table_has_every_engine_and_the_ort_vulkan_row(self):
        table = report.md_table(self.cells(), "vit-b16", "fp32")
        for label in ("Sharplight CUDA", "Sharplight Vulkan", "ORT CUDA EP", "ORT TensorRT EP", "TensorRT", "Sharplight CPU",
                      "ORT CPU EP", "ORT Vulkan"):
            self.assertIn(f"| {label} |", table)


class MacRows(unittest.TestCase):
    """#1493: the Mac mini's folder (Metal / CoreML / arm64 CPU) merged with the first host's."""

    def cells(self):
        linux, mac = tempfile.mkdtemp(dir=TMP), tempfile.mkdtemp(dir=TMP)
        status(linux, [["vit-b16", "fp32", e, b, "ok", ips, 1000 * b / ips, 1000 * b / ips, ""] for e, ips in
                       (("sharplight-cuda", 2000), ("ort-cuda", 1500), ("sharplight-cpu", 60), ("ort-cpu", 40)) for b in common.BATCHES]
               + [["vit-b16", "fp32", "ort-vulkan", b, "n/a", "", "", "", "ONNX Runtime has no Vulkan EP"] for b in common.BATCHES])
        status(mac, [["vit-b16", "fp32", e, b, "ok", ips, 1000 * b / ips, 1000 * b / ips, ""] for e, ips in
                     (("sharplight-metal", 200), ("ort-coreml", 300), ("sharplight-cpu-arm64", 30), ("ort-cpu-arm64", 29))
                     for b in common.BATCHES]
               + [["vit-b16", "fp32", "tensorrt-mac", b, "n/a", "", "", "", "TensorRT is NVIDIA-only"] for b in common.BATCHES])
        with open(os.path.join(mac, "cells", "ort-coreml_vit-b16-fp32_b8.json"), "w") as f:
            json.dump({"loadS": 4.2, "coremlNodes": 900, "graphNodes": 1000, "coremlPartitions": 3}, f)
        return report.load_all([linux, mac])

    def test_tally_has_a_comparison_per_device_class_and_metal_gaps(self):
        won, total, gaps = report.tally(self.cells())
        self.assertEqual((9, 12), (won, total))  # CUDA, CPU, Mac CPU won; Metal 200 vs CoreML 300 lost
        self.assertEqual(3, len(gaps))
        self.assertEqual({"mac-gpu"}, {g["class"] for g in gaps})
        self.assertEqual("ORT CoreML EP", gaps[0]["best"])

    def test_chart_puts_the_mac_panels_below_with_dotted_metal_lines(self):
        panels = report.chart(self.cells(), "vit-b16", "fp32")
        self.assertEqual([report.CLASSES[c] for c in ("gpu", "cpu", "mac-gpu", "mac-cpu")], [p["title"] for p in panels])
        svg = report.sr.svg_line_chart("t", "s", panels, list(common.BATCHES), "batch size", "images/s", report.LEGEND)
        self.assertIn('stroke-dasharray="2 3"', svg)  # Metal dotted
        self.assertIn(">Metal</text>", svg)  # dash legend
        one_row = report.sr.svg_line_chart("t", "s", panels[:2], list(common.BATCHES), "batch size", "images/s", report.LEGEND)
        h = lambda x: int(x.split('height="')[1].split('"')[0])  # noqa: E731
        w = lambda x: int(x.split('width="')[1].split('"')[0])  # noqa: E731
        self.assertEqual(w(one_row), w(svg))  # two panels per row
        self.assertGreater(h(svg), h(one_row))

    def test_table_has_the_coreml_coverage_and_the_tensorrt_na_row(self):
        table = report.md_table(self.cells(), "vit-b16", "fp32")
        self.assertIn("| Sharplight Metal |", table)
        self.assertIn("CoreML: 900 of 1000 nodes, 3 partitions", table)
        self.assertIn("| TensorRT (Mac) | *n/a: TensorRT is NVIDIA-only* |", table)
        self.assertIn("| ORT Vulkan |", table)
        self.assertIn("Sharplight Metal load", report.build_times(self.cells()))

    def test_coreml_capability_line_is_parsed(self):
        import ort_cell
        log = ("I: CoreMLExecutionProvider::GetCapability, number of partitions supported by CoreML: 1 number of nodes in the graph: "
               "40 number of nodes supported by CoreML: 40\nI: CoreMLExecutionProvider::GetCapability, number of partitions supported "
               "by CoreML: 2 number of nodes in the graph: 1200 number of nodes supported by CoreML: 1150\n")
        self.assertEqual({"coremlPartitions": 2, "graphNodes": 1200, "coremlNodes": 1150}, ort_cell.coreml_coverage(log))
        self.assertEqual({}, ort_cell.coreml_coverage("nothing"))


if __name__ == "__main__":
    unittest.main()
