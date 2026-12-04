#!/usr/bin/env python3
"""textcheck.py's garbage rules on fixed texts (#1450: a reference without letters must not make worded answers foreign).
run: python3 bench/test_textcheck.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import textcheck  # noqa: E402

ARGS = SimpleNamespace(min_words=3, repeat=6, symbols=0.25)
PROMPT = textcheck.PROMPTS[6]  # "Q: What are three good reasons to learn a second language?\nA:"
LETTERLESS = " 1. 2. 3. 1. 2. 3. 1. 2. 3. 1. 2."  # #1025's single-request reference (Qwen3-30B-A3B-GPTQ-Int4, CUDA)
WORDED = " 1. Career opportunities. 2. Cultural understanding. 3. Cognitive benefits."


def flags(ref, text, prompt=PROMPT):
    return textcheck.judge(ref, text, ARGS, prompt)[0]


class ScriptRule(unittest.TestCase):
    def test_letterless_reference_accepts_latin_answer_to_english_prompt(self):
        self.assertFalse([f for f in flags(LETTERLESS, WORDED) if f.startswith("script:")])

    def test_letterless_reference_still_flags_a_foreign_script(self):
        self.assertIn("script:CJK", flags(LETTERLESS, " 1. 职业机会。 2. 文化理解。 3. 认知好处。"))

    def test_foreign_script_against_latin_reference(self):
        self.assertIn("script:CYRILLIC", flags(" Learning a language opens doors.", " Learning a language открывает двери."))

    def test_without_prompt_the_reference_alone_decides(self):
        self.assertIn("script:LATIN", flags(LETTERLESS, WORDED, prompt=""))

    def test_rejudge_uses_the_prompt(self):
        report = {"prompts": 8, "references": [""] * 6 + [LETTERLESS],
                  "waves": [{"requests": 1, "rows": [{"i": 0, "prompt": 6, "text": WORDED, "flags": ["script:LATIN"]}]}]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            with open(path, "w") as f:
                json.dump(report, f)
            r = subprocess.run([sys.executable, os.path.join(HERE, "textcheck.py"), "--rejudge", path, "--max-early", "1"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 garbage", r.stdout)  # parting at word 3 is early, not garbage; --max-early 1 lets it pass


if __name__ == "__main__":
    unittest.main()
