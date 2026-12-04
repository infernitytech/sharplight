#!/usr/bin/env python3
"""#1379: merging a one-row re-run into a full host folder keeps the other rows of status.tsv / checkpoints.tsv / passes.tsv.
run: python3 bench/s1292/test_best_pass.py   (also runs best_pass.py's doctests)"""
import doctest
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import best_pass  # noqa: E402


def result(d, eng, name, pp, tg):
    with open(os.path.join(d, f"{eng}_{name}.txt"), "w") as f:
        for n in (512, 4096):
            f.write(f"[N={n}] prefill {n} tokens, 3 runs, per run: prefill {pp:.1f} ± 1.0 tok/s of {n}, "
                    f"decode {tg:.1f} ± 0.1 tok/s\n")


def read(path):
    with open(path) as f:
        return f.read()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


class MergeIntoHostFolder(unittest.TestCase):
    def test_rerun_of_one_row_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "results", "host")
            os.makedirs(dest)
            rows = [("a-q8", "sharplight-cuda"), ("b-nvfp4", "sharplight-vulkan"), ("c-fp8", "sharplight-cuda")]
            for name, eng in rows:
                result(dest, eng, name, 100, 10)
            write(os.path.join(dest, "status.tsv"), "".join(f"{n}\t{e}\tok\t2/2\t\n" for n, e in rows))
            write(os.path.join(dest, "checkpoints.tsv"), "".join(f"{n}\t{e}\torg/{n}\t-\n" for n, e in rows))
            write(os.path.join(dest, "passes.tsv"),
                  "# name\tengine\tchosen pass\tgeomean pass 1\tgeomean pass 2\tgeomean pass 3\n# a note\n"
                  + "".join(f"{n}\t{e}\tpass1\t31.62\t30.00\t29.00\n" for n, e in rows))
            # a re-run of b-nvfp4 / sharplight-vulkan, two passes holding the files themselves (no <host> subfolder)
            passes = []
            for i, (pp, tg) in enumerate([(200, 20), (300, 30)]):
                p = os.path.join(tmp, "s1343", f"pass{i + 1}")
                os.makedirs(p)
                result(p, "sharplight-vulkan", "b-nvfp4", pp, tg)
                write(os.path.join(p, "status.tsv"), f"b-nvfp4\tsharplight-vulkan\tok\t2/2\tpass{i + 1}\n")
                write(os.path.join(p, "checkpoints.tsv"), "b-nvfp4\tsharplight-vulkan\torg/new\t-")  # no final newline
                passes.append(p)
            subprocess.run([sys.executable, os.path.join(HERE, "best_pass.py"), dest] + passes, check=True)

            status = read(os.path.join(dest, "status.tsv")).splitlines()
            self.assertEqual(status, ["a-q8\tsharplight-cuda\tok\t2/2\t", "b-nvfp4\tsharplight-vulkan\tok\t2/2\tpass2",
                                      "c-fp8\tsharplight-cuda\tok\t2/2\t"])
            ckpts = read(os.path.join(dest, "checkpoints.tsv")).splitlines()
            self.assertEqual(ckpts, ["a-q8\tsharplight-cuda\torg/a-q8\t-", "b-nvfp4\tsharplight-vulkan\torg/new\t-",
                                     "c-fp8\tsharplight-cuda\torg/c-fp8\t-"])
            passes_tsv = read(os.path.join(dest, "passes.tsv")).splitlines()
            self.assertEqual(passes_tsv[:2], ["# name\tengine\tchosen pass\tgeomean pass 1\tgeomean pass 2\tgeomean pass 3",
                                              "# a note"])
            self.assertEqual(passes_tsv[2], "a-q8\tsharplight-cuda\tpass1\t31.62\t30.00\t29.00")
            self.assertEqual(passes_tsv[3], "b-nvfp4\tsharplight-vulkan\tpass2\t63.25\t94.87")
            self.assertEqual(passes_tsv[4], "c-fp8\tsharplight-cuda\tpass1\t31.62\t30.00\t29.00")
            self.assertEqual(len(passes_tsv), 5)
            # the chosen pass's file replaced dest's, the other rows' files are untouched
            self.assertIn("prefill 300.0", read(os.path.join(dest, "sharplight-vulkan_b-nvfp4.txt")))
            self.assertIn("prefill 100.0", read(os.path.join(dest, "sharplight-cuda_a-q8.txt")))

    def test_engines_left_out_of_the_rerun_keep_their_status(self):
        # #1383: ENGINES=sharplight-cuda into a fresh pass dir writes `skipped / not in ENGINES` for vllm and llama-cuda
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "results", "host")
            os.makedirs(dest)
            result(dest, "sharplight-cuda", "q-w4a16", 100, 10)
            write(os.path.join(dest, "vllm_q-w4a16.json"), "{}")
            write(os.path.join(dest, "status.tsv"), "q-w4a16\tsharplight-cuda\tok\t2/2\t\nq-w4a16\tvllm\tok\t4/4\t\n")
            write(os.path.join(dest, "checkpoints.tsv"), "q-w4a16\tsharplight-cuda\torg/q\t-\nq-w4a16\tvllm\torg/q\t-\n")
            passes = []
            for i, pp in enumerate([200, 300]):
                p = os.path.join(tmp, f"pass{i + 1}", "host")
                os.makedirs(p)
                result(p, "sharplight-cuda", "q-w4a16", pp, 20)
                skipped = "" if i else "q-w4a16\tvllm\tskipped\t0\tnot in ENGINES\n"
                write(os.path.join(p, "status.tsv"), f"q-w4a16\tsharplight-cuda\tok\t2/2\tpass{i + 1}\n{skipped}"
                      "q-w4a16\tllama-cuda\tskipped\t0\tnot in ENGINES\n")
                write(os.path.join(p, "checkpoints.tsv"), "q-w4a16\tsharplight-cuda\torg/q2\t-\n")
                passes.append(p)
            subprocess.run([sys.executable, os.path.join(HERE, "best_pass.py"), dest] + passes, check=True)

            # vllm keeps its measured line; llama-cuda had none in dest, so the placeholder is recorded as run.sh would
            self.assertEqual(read(os.path.join(dest, "status.tsv")).splitlines(),
                             ["q-w4a16\tllama-cuda\tskipped\t0\tnot in ENGINES", "q-w4a16\tsharplight-cuda\tok\t2/2\tpass2",
                              "q-w4a16\tvllm\tok\t4/4\t"])
            self.assertEqual(read(os.path.join(dest, "checkpoints.tsv")).splitlines(),
                             ["q-w4a16\tsharplight-cuda\torg/q2\t-", "q-w4a16\tvllm\torg/q\t-"])
            self.assertTrue(os.path.exists(os.path.join(dest, "vllm_q-w4a16.json")))

    def test_measured_line_of_one_pass_wins_over_skipped_of_another(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "host")
            os.makedirs(dest)
            passes = []
            for i, line in enumerate(["x\tvllm\tskipped\t0\tnot in ENGINES\n", "x\tvllm\tfail\t0\tout of memory\n"]):
                p = os.path.join(tmp, f"pass{i + 1}")
                os.makedirs(p)
                write(os.path.join(p, "status.tsv"), line)
                passes.append(p)
            subprocess.run([sys.executable, os.path.join(HERE, "best_pass.py"), dest] + passes, check=True)
            self.assertEqual(read(os.path.join(dest, "status.tsv")), "x\tvllm\tfail\t0\tout of memory\n")

    def test_new_dest_gets_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "passes.tsv")
            best_pass.write_passes(path, {("x", "llama-cuda"): "x\tllama-cuda\tpass1\t1.00\t2.00\n"})
            self.assertEqual(read(path),
                             "# name\tengine\tchosen pass\tgeomean pass 1\tgeomean pass 2\nx\tllama-cuda\tpass1\t1.00\t2.00\n")


def load_tests(loader, tests, _ignore):
    tests.addTests(doctest.DocTestSuite(best_pass))
    return tests


if __name__ == "__main__":
    unittest.main()
