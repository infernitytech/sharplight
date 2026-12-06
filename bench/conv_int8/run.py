"""Stand-alone harness for conv_int8.cu (#1724 / #1789): the ResNet-18 (224 px) int8 convolutions with the configurations
GraphLowerer.ConvInt8.cs's ChooseConvInt8 picks (mirrored here), random int8 x / weights, every 5th output pixel against a CPU reference,
whole-output hashes (compare them between kernel variants for bit-identity), minimum of 10 rounds x 200 launches.

  python3 bench/conv_int8/run.py <kernel .cu> <base|halo> <batches, e.g. 1,8,32> [shape filter, e.g. "3x3"]

Env: NVCC (default nvcc), NVCC_FLAGS (e.g. -allow-unsupported-compiler), ARCH (89), SMS (128), MAXSH (101376 = 99 KB), Y8ONLY=1 (int8
output only, as most ResNet convs store), EXTRA="MACRO=1 ..." (extra -D macros), HALO_S2=1. "halo" sets CI8_HALO / CI8_HREG / CI8_HBUFS
for the #1789 experiment kernel (artifact experiments/issue-1789-conv-int8-halo.tar.gz); main's kernel ignores them.
Not mirrored: #1790's space-to-depth stem (the engine runs the 7x7 s2 stem as 4x4 s1 over 16 channels; this harness keeps CP = 4).
"""
import subprocess, sys, os, math, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
CU = os.environ.get('NVCC', 'nvcc')
ARCH = os.environ.get('ARCH', '89')
KF = sys.argv[1]        # kernel file
mode = sys.argv[2]      # base | halo
batches = [int(b) for b in sys.argv[3].split(',')]
only = sys.argv[4] if len(sys.argv) > 4 else None
UNITS, MAXSH = int(os.environ.get('SMS', '128')), int(os.environ.get('MAXSH', '101376'))
# name, c, h, o, k, s, p, count
SH = [('stem', 3, 224, 64, 7, 2, 3, 1), ('3x3 64', 64, 56, 64, 3, 1, 1, 4), ('3x3s2 64-128', 64, 56, 128, 3, 2, 1, 1), ('1x1s2 64-128', 64, 56, 128, 1, 2, 0, 1),
      ('3x3 128', 128, 28, 128, 3, 1, 1, 3), ('3x3s2 128-256', 128, 28, 256, 3, 2, 1, 1), ('1x1s2 128-256', 128, 28, 256, 1, 2, 0, 1),
      ('3x3 256', 256, 14, 256, 3, 1, 1, 3), ('3x3s2 256-512', 256, 14, 512, 3, 2, 1, 1), ('1x1s2 256-512', 256, 14, 512, 1, 2, 0, 1),
      ('3x3 512', 512, 7, 512, 3, 1, 1, 3)]
def div(a, b): return (a + b - 1) // b
def tiles(pix, o, steps):
    wm, wn = (2, 4) if o >= 256 else (4, 2)
    if div(pix, wm * 32) * div(o, wn * 32) * 2 >= UNITS: return (wm, wn, 1, steps)
    blocks = div(pix, 64) * div(o, 64)
    split = max(1, min(8, min((2 * UNITS // 3 + blocks // 2) // blocks, steps // 6)))
    per = div(steps, split)
    return (2, 2, div(steps, per), per)
def smem(cfg, bk): return 3 * (cfg[0] * 32 + cfg[1] * 32) * (bk + 16)
def choose(pix, o, steps):
    cfg = tiles(pix, o, steps)
    if steps % 2 or steps < 8: return cfg, 64   # ConvInt8WideMinSteps (#1790)
    wide = steps // 2; per = div(wide, cfg[2])
    deep = (cfg[0], cfg[1], div(wide, per), per)
    return (deep, 128) if smem(deep, 128) <= MAXSH else (cfg, 64)
def region(bm, ho, wo, s, k):
    hv, wv = (ho - 1) * s + k, (wo - 1) * s + k
    hwo = ho * wo
    def v(m): n, r = divmod(m, hwo); oh, ow = divmod(r, wo); return (n * hv + oh * s) * wv + ow * s
    return max(v(i * bm + bm - 1) - v(i * bm) for i in range(hwo)) + (k - 1) * wv + (k - 1) + 1
tot = {}
for nb in batches:
    total = 0
    for name, c, h, o, k, s, p, cnt in SH:
        if only and only not in name: continue
        cp = 4 if c <= 4 else (8 if c <= 8 else div(c, 16) * 16)
        chunk = 4 if cp == 4 else (8 if cp == 8 else 16)
        kp = div(k * k * cp, 64) * 64
        ho = (h + 2 * p - k) // s + 1
        cfg, bk = choose(nb * ho * ho, o, kp // 64)
        d = dict(C=c, CP=cp, CHUNK=chunk, H=h, W=h, O=o, HO=ho, WO=ho, KH=k, KW=k, SH=s, SW=s, PH=p, PW=p, DH=1, DW=1, KP=kp, FM=2, FN=4,
                 HAS_BIAS=1, CI8_Y=1, CI8_Y8=1, CI8_B_CA=1, WARPS_M=cfg[0], WARPS_N=cfg[1], SPLIT=cfg[2], KPS=cfg[3], CI8_BK=bk, CI8_STAGES=3, NB=nb)
        if os.environ.get('Y8ONLY'): d['CI8_Y'] = 0
        if mode == 'halo' and k * k >= 2 and cp % bk == 0 and (s == 1 or os.environ.get('HALO_S2')):
            reg = region(cfg[0] * 32, ho, ho, s, k)
            bufs = 1 if cp == bk else 2
            if bufs * reg * (bk + 16) + 3 * cfg[1] * 32 * (bk + 16) <= MAXSH:
                d.update(CI8_HALO=1, CI8_HREG=reg, CI8_HBUFS=bufs)
        for kv in os.environ.get('EXTRA', '').split():
            a, b = kv.split('='); d[a] = int(b)
        key = hashlib.md5((open(KF).read() + open(os.path.join(HERE, 'harness.cu')).read() + repr(sorted(d.items()))).encode()).hexdigest()[:12]
        exe = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'conv_int8_harness', key)
        os.makedirs(os.path.join(os.environ.get('TMPDIR', '/tmp'), 'conv_int8_harness'), exist_ok=True)
        if not os.path.exists(exe):
            cmd = [CU, *os.environ.get('NVCC_FLAGS', '').split(), '-O3', '-std=c++17', '-gencode', f'arch=compute_{ARCH},code=sm_{ARCH}', f'-DKFILE="{KF}"'] + [f'-D{a}={int(b)}' for a, b in d.items()] + [os.path.join(HERE, 'harness.cu'), '-o', exe]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode: print(name, r.stderr[-3000:]); sys.exit(1)
        out = subprocess.run([exe], capture_output=True, text=True).stdout.strip()
        us = float(out.split(' us')[0].split()[-1]); total += us * cnt
        print(f'b{nb:<3} {name:15} {"halo" if d.get("CI8_HALO") else "    "} cfg {cfg} bk {bk} {out}')
    print(f'b{nb} weighted total {total:.1f}')
