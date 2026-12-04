#!/usr/bin/env python3
"""#1388 / #1392: simple_report.py draws one line chart per model x family x phase: panels per file pairing (GGUF: Sharplight vs
llama.cpp, safetensors: Sharplight vs vLLM) and backend, fixed engine colours, CUDA solid / Vulkan dashed / Metal dotted, the
commit of every Sharplight row and the merged changes it predates, and a collapsed table of the numbers.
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


def sharplight(d, eng, name, rates, commit="abc1234"):
    with open(os.path.join(d, f"{eng}_{name}.txt"), "w") as f:
        f.write(f"# {commit} <repo>/sharplight --provider x --batch 2048\n")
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
        h = os.path.join(self.tmp.name, "gpu-host")
        mac = os.path.join(self.tmp.name, "Mac-mini")
        os.makedirs(h)
        os.makedirs(mac)
        # Gemma: both Sharplight files on CUDA and Vulkan, llama.cpp on the GGUF, vLLM on the safetensors.
        sharplight(h, "sharplight-cuda", "e4b-q4_k_m", {512: (3000, 200), 4096: (2900, 190)}, "aaa1111")
        sharplight(h, "sharplight-cuda", "e4b-w4a16", {512: (2000, 250), 4096: (1900, 240)}, "bbb2222")
        llama(h, "llama-cuda", "e4b-q4_k_m", {512: (1000, 150), 4096: (2950, 180)})
        vllm(h, "vllm", "e4b-w4a16", {512: (2500, 100), 4096: (900, 90)})
        sharplight(h, "sharplight-vulkan", "e4b-q4_k_m", {512: (100, 10), 4096: (90, 9)})
        llama(h, "llama-vulkan", "e4b-q4_k_m", {512: (50, 5), 4096: (45, 4.5)})
        sharplight(mac, "sharplight-metal", "e4b-w4a16", {512: (30, 4), 4096: (28, 3.8)})
        vllm(mac, "vllm-metal", "e4b-mlx-4bit", {512: (25, 3), 4096: (20, 2.5)})
        with open(os.path.join(h, "status.tsv"), "w") as f:
            f.write("e4b-w4a16\tvllm-vulkan\tn/a\t0\tvLLM has no Vulkan backend\n")
        # Qwen: CUDA + Vulkan only.
        sharplight(h, "sharplight-vulkan", "qwen27b-q4_k_m", {512: (3000, 75), 4096: (3100, 74)}, "0dd0001")
        llama(h, "llama-vulkan", "qwen27b-q4_k_m", {512: (2800, 66), 4096: (3000, 65)})
        self.data, self.status, _ = table.load([self.tmp.name])
        self.manifest = table.load_manifest()
        self.commits = simple_report.sharplight_commits([self.tmp.name])

    def tearDown(self):
        self.tmp.cleanup()

    def panels(self, model, phase, is_ancestor=lambda change, commit: None):
        panels, ctxs = simple_report.collect(self.data, self.status, self.manifest, model, "q4", phase, self.commits,
                                             is_ancestor)
        return {(p["backend"], p["pairing"]): p for p in panels}, ctxs

    def test_every_panel_pairs_the_same_file(self):
        p, ctxs = self.panels("e4b", "tg")
        self.assertEqual([512, 4096], ctxs)
        gguf = p[("cuda", "gguf")]["series"]
        self.assertEqual([("sharplight", "q4_k_m"), ("llama", "q4_k_m")], [(s["engine"], s["row"]) for s in gguf])
        hf = p[("cuda", "hf")]["series"]
        self.assertEqual([("sharplight", "w4a16"), ("vllm", "w4a16")], [(s["engine"], s["row"]) for s in hf])
        # Sharplight is drawn once per file, so its slower W4A16 decode is not hidden behind the faster file.
        self.assertEqual(250, hf[0]["values"][512])
        self.assertEqual(200, gguf[0]["values"][512])

    def test_metal_vllm_runs_the_mlx_file_and_says_so(self):
        p, _ = self.panels("e4b", "pp")
        metal = p[("metal", "hf")]
        self.assertEqual("mlx-4bit", metal["series"][1]["row"])
        self.assertIn("MLX", metal["label"])

    def test_engine_without_a_backend_keeps_its_reason(self):
        p, _ = self.panels("e4b", "tg")
        vk = p[("vulkan", "hf")]["series"]
        self.assertEqual("not available (no Vulkan backend)", vk[-1]["reason"])
        self.assertEqual({}, vk[-1]["values"])

    def test_model_not_measured_on_a_backend_gets_one_line(self):
        p, _ = self.panels("qwen27b", "tg")
        self.assertEqual("not measured: 27B doesn't fit a 16 GB Mac", p[("metal", None)]["note"])
        svg = simple_report.svg_chart("t", "s", list(p.values()), [512, 4096])
        self.assertEqual(1, svg.count("fit a 16 GB Mac"))

    def test_sharplight_rows_name_their_commit_and_the_changes_they_predate(self):
        p, _ = self.panels("qwen27b", "pp", is_ancestor=lambda change, commit: False)
        sl = p[("vulkan", "gguf")]["series"][0]
        self.assertEqual("0dd0001", sl["commit"])
        self.assertEqual([1332], [c["issue"] for c in sl["predates"]])
        # Decode is not what #1332 changes, and a commit that contains it is not marked.
        tg, _ = self.panels("qwen27b", "tg", is_ancestor=lambda change, commit: False)
        self.assertEqual([], tg[("vulkan", "gguf")]["series"][0]["predates"])
        ok, _ = self.panels("qwen27b", "pp", is_ancestor=lambda change, commit: True)
        self.assertEqual([], ok[("vulkan", "gguf")]["series"][0]["predates"])
        svg = simple_report.svg_chart("t", "s", list(p.values()), [512, 4096])
        self.assertIn("Sharplight at 0dd0001, predates #1332", svg)

    def test_chart_styles_engines_and_backends(self):
        p, ctxs = self.panels("e4b", "pp")
        svg = simple_report.svg_chart("title", "sub", list(p.values()), ctxs)
        self.assertTrue(svg.startswith("<svg xmlns=\"http://www.w3.org/2000/svg\""))
        self.assertIn('<rect width=', svg)  # own light background
        self.assertIn('fill="#ffffff"', svg)
        for colour in simple_report.COLOURS.values():
            self.assertIn(f'stroke="{colour}"', svg)
        self.assertIn('stroke-dasharray="7 4"', svg)  # Vulkan dashed
        self.assertIn('stroke-dasharray="0.1 5"', svg)  # Metal dotted
        self.assertIn(">2.90K<", svg)  # readable units at the line ends
        self.assertNotIn("http", svg.replace("http://www.w3.org/2000/svg", ""))  # self-contained

    def test_units(self):
        self.assertEqual("29.5K", simple_report.fmt(29492))
        self.assertEqual("2.99K", simple_report.fmt(2990))
        self.assertEqual("285", simple_report.fmt(285.2))
        self.assertEqual("44.2", simple_report.fmt(44.21))
        self.assertEqual("60K", simple_report.tick(60000))
        self.assertEqual("2.5K", simple_report.tick(2500))
        self.assertEqual(4 * simple_report.nice_step(47500), 60000)

    def test_writes_markdown_html_and_svgs(self):
        out = os.path.join(self.tmp.name, "out")
        os.makedirs(out)
        md, page = os.path.join(out, "r.md"), os.path.join(out, "r.html")
        subprocess.run([sys.executable, os.path.join(HERE, "simple_report.py"), self.tmp.name, "--families", "q4",
                        "--model", "e4b,qwen27b", "--md", md, "--html", page, "--svg-dir", os.path.join(out, "svg"),
                        "--heading", "#0: test"], check=True)
        text = open(md).read()
        self.assertTrue(text.startswith("# #0: test\n\n" + simple_report.FAIRNESS))
        self.assertIn("![Gemma 4 E4B-it 4-bit: Writing the answer](svg/e4b-q4-tg.svg)", text)
        self.assertIn("## Qwen3.8-27B (dense)", text)
        self.assertIn("<details><summary>", text)
        self.assertIn("| CUDA | safetensors | Sharplight (safetensors W4A16) | 2,000 | 1,900 | `bbb2222` |", text)
        self.assertIn("vLLM (MLX 4-bit)", text)
        self.assertIn("not measured: 27B doesn't fit a 16 GB Mac", text)
        self.assertIn("<svg", open(page).read())
        self.assertEqual(["e4b-q4-pp.svg", "e4b-q4-tg.svg", "qwen27b-q4-pp.svg", "qwen27b-q4-tg.svg"],
                         sorted(os.listdir(os.path.join(out, "svg"))))


if __name__ == "__main__":
    unittest.main()
