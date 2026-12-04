#!/usr/bin/env python3
"""#1388 / #1392 / #1444: simple_report.py draws one figure per model x family x phase with one bar chart per context size: a bar
per engine x backend (an engine's fastest file of the bit width, no file formats shown), fixed engine colours, the commit of every
Sharplight bar and the merged changes it predates, and a collapsed table of the numbers.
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

    def groups(self, model, phase, is_ancestor=lambda change, commit: None):
        groups, ctxs = simple_report.collect(self.data, self.status, self.manifest, model, "q4", phase, self.commits,
                                             is_ancestor)
        return {g["backend"]: g for g in groups}, ctxs

    def bars(self, group):
        return {b["engine"]: b for b in group["bars"]}

    def test_one_bar_per_engine_and_backend_at_its_fastest_file(self):
        g, ctxs = self.groups("e4b", "tg")
        self.assertEqual([512, 4096], ctxs)
        self.assertEqual(["cuda", "vulkan", "metal"], list(g))
        cuda = self.bars(g["cuda"])
        self.assertEqual(["sharplight", "llama", "vllm"], list(cuda))
        # Sharplight: W4A16 decodes faster than Q4_K_M, whatever the format; prefill takes the GGUF.
        self.assertEqual({512: 250, 4096: 240}, cuda["sharplight"]["values"])
        self.assertEqual("e4b-w4a16", cuda["sharplight"]["files"][512])
        pp, _ = self.groups("e4b", "pp")
        self.assertEqual({512: 3000, 4096: 2900}, self.bars(pp["cuda"])["sharplight"]["values"])
        self.assertEqual(["aaa1111"], self.bars(pp["cuda"])["sharplight"]["commits"])
        self.assertEqual({512: 150, 4096: 180}, cuda["llama"]["values"])
        # On Metal vLLM's bar is vllm-metal's MLX file.
        self.assertEqual({512: 3, 4096: 2.5}, self.bars(g["metal"])["vllm"]["values"])

    def test_engine_without_a_backend_keeps_its_reason(self):
        g, _ = self.groups("e4b", "tg")
        vk = self.bars(g["vulkan"])["vllm"]
        self.assertEqual("not available (no Vulkan backend)", vk["reason"])
        self.assertEqual({}, vk["values"])

    def test_model_not_measured_on_a_backend_gets_one_line(self):
        g, ctxs = self.groups("qwen27b", "tg")
        self.assertEqual("not measured: 27B doesn't fit a 16 GB Mac", g["metal"]["note"])
        svg = simple_report.svg_chart("t", "s", list(g.values()), ctxs)
        self.assertEqual(len(ctxs), svg.count("fit a 16 GB Mac"))  # once per context-size chart

    def test_sharplight_bars_name_their_commit_and_the_changes_they_predate(self):
        g, _ = self.groups("qwen27b", "pp", is_ancestor=lambda change, commit: False)
        sl = self.bars(g["vulkan"])["sharplight"]
        self.assertEqual(["0dd0001"], sl["commits"])
        self.assertEqual([1332], [c["issue"] for c in sl["predates"]])
        # Decode is not what #1332 changes, and a commit that contains it is not marked.
        tg, _ = self.groups("qwen27b", "tg", is_ancestor=lambda change, commit: False)
        self.assertEqual([], self.bars(tg["vulkan"])["sharplight"]["predates"])
        ok, _ = self.groups("qwen27b", "pp", is_ancestor=lambda change, commit: True)
        self.assertEqual([], self.bars(ok["vulkan"])["sharplight"]["predates"])
        self.assertIn("`0dd0001` (before #1332)", simple_report.md_numbers(list(g.values()), [512, 4096]))

    def test_chart_is_one_bar_chart_per_context_size_without_file_formats(self):
        g, ctxs = self.groups("e4b", "pp")
        svg = simple_report.svg_chart("title", "sub", list(g.values()), ctxs, "pp")
        self.assertTrue(svg.startswith("<svg xmlns=\"http://www.w3.org/2000/svg\""))
        self.assertIn('fill="#ffffff"', svg)  # own light background
        self.assertIn(">prompt of 512 tokens<", svg)
        self.assertIn(">prompt of 4K tokens<", svg)
        for colour in simple_report.COLOURS.values():
            self.assertIn(f'fill="{colour}"', svg)
        for word in ("GGUF", "safetensors", "MLX", "W4A16", "Q4_K_M"):
            self.assertNotIn(word, svg)
        # 3 CUDA + 2 Vulkan + 2 Metal bars per context size, the fastest of a backend in bold.
        self.assertEqual(7 * len(ctxs), svg.count("<path d="))
        self.assertIn('font-weight="700" fill="#191919">3.00K<', svg)
        self.assertIn('font-weight="400" fill="#191919">2.50K<', svg)
        self.assertIn("not available (no Vulkan backend)", svg)
        self.assertNotIn("http", svg.replace("http://www.w3.org/2000/svg", ""))  # self-contained

    def test_tally_compares_bars_of_the_same_backend(self):
        g, ctxs = self.groups("e4b", "tg")
        t = simple_report.tally([("e4b", "q4", "tg", "", list(g.values()), ctxs)])
        self.assertEqual((4, 4), t["llama"])  # CUDA + Vulkan x 2 contexts (no llama.cpp run on Metal here)
        self.assertEqual((4, 4), t["vllm"])  # CUDA + Metal x 2

    def test_intro_markdown_becomes_html(self):
        self.assertEqual('see <a href="1392.md">#1392</a> and <code>a.py</code> &lt;x&gt;',
                         simple_report.inline_html("see [#1392](1392.md) and `a.py` <x>"))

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
        self.assertTrue(text.startswith("# #0: test\n\nSpeed in **tokens per second**"))
        self.assertIn("![Gemma 4 E4B-it 4-bit: Writing the answer](svg/e4b-q4-tg.svg)", text)
        self.assertIn("## Qwen3.8-27B (dense)", text)
        self.assertIn("<details><summary>", text)
        self.assertIn("| CUDA (gpu-host) | Sharplight | 3,000 | 2,900 | `aaa1111` |", text)
        self.assertIn("| Metal (Apple M6) | vLLM | 25.0 | 20.0 |  |", text)
        self.assertIn("not measured: 27B doesn't fit a 16 GB Mac", text)
        self.assertIn("<svg", open(page).read())
        self.assertEqual(["e4b-q4-pp.svg", "e4b-q4-tg.svg", "qwen27b-q4-pp.svg", "qwen27b-q4-tg.svg"],
                         sorted(os.listdir(os.path.join(out, "svg"))))


if __name__ == "__main__":
    unittest.main()
