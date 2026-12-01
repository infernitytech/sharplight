#!/usr/bin/env python3
"""usage: fg.py <rounds>; interleaved decode runs under SHARPLIGHT_CPU_PIN=0|core|cache (#625) that record, per run, the mean number of
CPUs other processes used meanwhile (/proc/stat busy time minus the run's own rusage): foreign=N.NN. The variant order rotates per
round. Run from the repository root; summary: fg.py --summary <file> (quiet = foreign < 2, the rest is reported apart)."""
import os, re, subprocess, sys, time, resource, collections, statistics
QUIET = 2.0
HOME = os.path.expanduser('~')
Q8 = HOME + '/models/gguf/Qwen3-0.6B-Q8_0.gguf'
TL = HOME + '/models/hf/quant/aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16'
CASES = [('q8', Q8, '0', 15), ('q8', Q8, '0', 16), ('q8', Q8, '0', 32), ('aqlm', TL, '0', 16), ('aqlm', TL, '0', 32), ('dense', TL, '1', 16), ('dense', TL, '1', 32)]
PROMPT = ' '.join(['The history of computing spans centuries, from the abacus to mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits.'] * 16)
def busy():
    v = [int(x) for x in open('/proc/stat').readline().split()[1:9]]
    return (sum(v) - v[3] - v[4]) / os.sysconf('SC_CLK_TCK')
def own():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime
def run(rounds):
    pins = ['0', 'core', 'cache']
    for r in range(rounds):
        for name, model, dense, t in CASES:
            for p in pins[r % 3:] + pins[:r % 3]:
                env = dict(os.environ, DOTNET_ROOT=HOME + '/.dotnet', SHARPLIGHT_CPU_PIN=p, SHARPLIGHT_CPU_THREADS=str(t), SHARPLIGHT_AQLM_DENSE=dense)
                b, o, w = busy(), own(), time.time()
                out = subprocess.run(['samples/Sharplight.Cli/bin/Release/net11.0/sharplight', model, '--cpu', '-p', PROMPT, '-n', '128', '--temp', '0'], env=env, capture_output=True, text=True, errors='replace')
                w = time.time() - w
                f = (busy() - b - (own() - o)) / w
                m = re.search(r'\(([\d.]+) tok/s\).*?generated: (\d+) tok, ([\d.]+) tok/s', out.stdout + out.stderr, re.S)
                print(f'case={name} threads={t} pin={p} round={r + 1} foreign={f:.2f} ' + (f'prompt={m[1]} gen={m[2]} decode={m[3]}' if m else 'FAILED'), flush=True)
def summary(path):
    d = collections.defaultdict(list)
    for l in open(path):
        m = re.search(r'case=(\S+) threads=(\d+) pin=(\S+) .*foreign=(-?[\d.]+) prompt=([\d.]+) gen=\d+ decode=([\d.]+)', l)
        if m: d[m[1], int(m[2]), 'quiet' if float(m[4]) < QUIET else 'contended', m[3]].append((float(m[6]), float(m[5])))
        else: print('skipped:', l.strip())
    for k in sorted({k[:3] for k in d}):
        for i, what in enumerate(('decode', 'prompt')):
            print(*k, what, '|', ' | '.join(f'{p}: {min(v):.1f}-{max(v):.1f} ({statistics.median(v):.1f}, {len(v)})' for p in ('0', 'core', 'cache') if (v := [x[i] for x in d.get(k + (p,), [])])))
if sys.argv[1] == '--summary': summary(sys.argv[2])
else: run(int(sys.argv[1]))
