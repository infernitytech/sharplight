#!/usr/bin/env python3
"""#1388: simple_report.py colours each backend x context scenario from fastest (green) to slowest (red), picks each engine's
fastest checkpoint of the family and shows engines without results with their reason.
run: python3 bench/s1292/test_simple_report.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simple_report  # noqa: E402
import table  # noqa: E402


def sharplight(d, eng, name, rates):
    with open(os.path.join(d, f"{eng}_{name}.txt"), "w") as f:
        for n, (pp, tg) in rates.items():
            f.write(f"[N={n}] prefill {n} tokens, 3 runs, per run: prefill {pp:.1f} ± 1.0 tok/s of {n}, "
                    f"decode {tg:.1f} ± 0.1 tok/s\n")


def llama(d, eng, name, rates):
    with open(os.path.join(d, f"{eng}_{name}.jsonl"), "w") as f:
        for n, (pp, tg) in rates.items():
            f.write(json.dumps({"n_prompt": n, "n_gen": 0, "avg_ts": pp, "stddev_ts": 1.0}) + "\n")
            f.write(json.dumps({"n_prompt": 0, "n_gen": 64, "n_depth": n, "avg_ts": tg, "stddev_ts": 0.1}) + "\n")


def vllm(d, eng, name, rates):
    res = {}
    for n, (pp, tg) in rates.items():
        res[f"pp{n}"] = {"tok_s_median": pp}
        res[f"tg{n}"] = {"tok_s_median": tg}
    with open(os.path.join(d, f"{eng}_{name}.json"), "w") as f:
        json.dump({"results": res}, f)


class SimpleReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.host = os.path.join(self.tmp.name, "gpu-host")
        os.makedirs(self.host)
        h = self.host
        # Sharplight: two 4-bit checkpoints, w4a16 faster at decode, q4_k_m faster at prefill.
        sharplight(h, "sharplight-cuda", "e4b-q4_k_m", {512: (3000, 200), 4096: (2900, 190)})
        sharplight(h, "sharplight-cuda", "e4b-w4a16", {512: (2000, 250), 4096: (1900, 240)})
        llama(h, "llama-cuda", "e4b-q4_k_m", {512: (1000, 150), 4096: (2950, 180)})
        vllm(h, "vllm", "e4b-w4a16", {512: (2500, 100), 4096: (900, 90)})
        sharplight(h, "sharplight-vulkan", "e4b-q4_k_m", {512: (100, 10), 4096: (90, 9)})
        llama(h, "llama-vulkan", "e4b-q4_k_m", {512: (50, 5), 4096: (45, 4.5)})
        with open(os.path.join(h, "status.tsv"), "w") as f:
            f.write("e4b-w4a16\tvllm-vulkan\tn/a\t0\tvLLM has no Vulkan backend\n")
        self.data, self.status, _ = table.load([self.tmp.name])
        self.manifest = table.load_manifest()

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, phase):
        rows, ctxs = simple_report.collect(self.data, self.status, self.manifest, "e4b", "q4", phase)
        return {(r["backend"], r["engine"]): r for r in rows}, ctxs

    def test_each_engine_shows_its_fastest_checkpoint_of_the_phase(self):
        tg, _ = self.rows("tg")
        pp, _ = self.rows("pp")
        self.assertEqual("W4A16 (QAT)", tg[("cuda", "sharplight")]["checkpoint"])
        self.assertEqual("Q4_K_M GGUF", pp[("cuda", "sharplight")]["checkpoint"])

    def test_scenarios_rank_engines_within_one_backend_and_context(self):
        tg, ctxs = self.rows("tg")
        self.assertEqual([512, 4096], ctxs)
        self.assertEqual(1.0, tg[("cuda", "sharplight")]["pos"][512])
        self.assertEqual(0.0, tg[("cuda", "vllm")]["pos"][512])
        self.assertAlmostEqual(1 / 3, tg[("cuda", "llama")]["pos"][512])
        # Vulkan is its own scenario: its slow numbers are not compared with CUDA's.
        self.assertEqual(1.0, tg[("vulkan", "sharplight")]["pos"][512])
        self.assertEqual(0.0, tg[("vulkan", "llama")]["pos"][512])
        pp, _ = self.rows("pp")
        self.assertEqual(1.0, pp[("cuda", "llama")]["pos"][4096])
        self.assertEqual(0.0, pp[("cuda", "llama")]["pos"][512])

    def test_engine_without_a_backend_is_listed_with_its_reason(self):
        tg, _ = self.rows("tg")
        self.assertEqual("not available", tg[("vulkan", "vllm")]["note"])
        self.assertEqual({}, tg[("vulkan", "vllm")]["values"])

    def test_colour_scale_runs_red_to_green(self):
        self.assertEqual(simple_report.rate(0.0)[:3], "#ee")  # red: high R
        green = simple_report.rate(1.0)
        self.assertGreater(int(green[3:5], 16), int(green[1:3], 16))

    def test_writes_markdown_html_and_svgs(self):
        out = os.path.join(self.tmp.name, "out")
        os.makedirs(out)
        md, page = os.path.join(out, "r.md"), os.path.join(out, "r.html")
        subprocess.run([sys.executable, os.path.join(HERE, "simple_report.py"), self.tmp.name, "--families", "q4",
                        "--md", md, "--html", page, "--svg-dir", os.path.join(out, "svg"), "--heading", "#0: test"],
                       check=True)
        text = open(md).read()
        self.assertTrue(text.startswith("# #0: test\n"))
        self.assertIn("![Gemma 4 E4B-it 4-bit: Writing the answer](svg/e4b-q4-tg.svg)", text)
        self.assertIn("🟩 **250**", text)
        self.assertIn("🟥 100", text)
        self.assertIn("not available", open(page).read())
        self.assertEqual(["e4b-q4-pp.svg", "e4b-q4-tg.svg"], sorted(os.listdir(os.path.join(out, "svg"))))


if __name__ == "__main__":
    unittest.main()
