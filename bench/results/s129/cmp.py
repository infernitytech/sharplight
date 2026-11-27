#!/usr/bin/env python3
"""Compares the generated text of ident/ runs: k = 0 vs k = 3 per variant, and each variant against def (cap 8) per k (log lines removed).

Variants: def (SHARPLIGHT_MMVQ_MAX_ROWS unset on main's rule, cap 8), cap4 (=4 on the same build), new (this branch's default)."""
import re, sys, os
LOG = re.compile(r'(Graph optimization|Loaded |Rows per forward|Compiling |Uploading |Compiled |slot \d|\d+ segment\(s\)|Ready \(|prompt: \d)[^\n]*\n?')
def text(path):
    """The prompt echo and the generated text: stderr log lines (which may start mid-line, after the echo) removed."""
    return LOG.sub('', open(path, encoding='utf-8').read()).strip()
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), 'ident')
TAGS = [t for t in ('def', 'cap4', 'new') if os.path.exists(f'{d}/{t}_vulkan_poem_k0.txt')]
for tag in TAGS:
    for prov in ('vulkan', 'cuda'):
        for p in ('poem', 'long', 'chat'):
            a, b = (text(f'{d}/{tag}_{prov}_{p}_k{k}.txt') for k in (0, 3))
            print(f'{tag:5} {prov:6} {p:5} k0 vs k3: {"identical" if a == b else "DIFFERENT"} ({len(a)} chars)')
for prov in ('vulkan', 'cuda'):
    for p in ('poem', 'long', 'chat'):
        for k in (0, 3):
            for t in TAGS[1:]:
                if os.path.exists(f'{d}/{t}_{prov}_{p}_k{k}.txt'):
                    a, b = text(f'{d}/def_{prov}_{p}_k{k}.txt'), text(f'{d}/{t}_{prov}_{p}_k{k}.txt')
                    print(f'{prov:6} {p:5} k{k}: def vs {t} {"identical" if a == b else "DIFFERENT"}')
