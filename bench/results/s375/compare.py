#!/usr/bin/env python3
"""Compares the generated ids of engine.sh's runs (<name>.ids, one line per chat) with a reference run: chats identical, and for the
others the first differing step. usage: compare.py <reference.ids> <run.ids>..."""
import sys

def load(p):
    return [line.split() for line in open(p)]

ref = load(sys.argv[1])
for path in sys.argv[2:]:
    run = load(path)
    same = sum(a == b for a, b in zip(ref, run))
    firsts = []
    for i, (a, b) in enumerate(zip(ref, run)):
        if a != b:
            k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            firsts.append(f"chat {i} at step {k}")
    print(f"{path}: {same} / {len(ref)} chats token-identical to {sys.argv[1]}" + (f"; first differences: {', '.join(firsts)}" if firsts else ""))
