#!/usr/bin/env python3
"""Checks the register exchange of hip_wmma.slang (#2076) without an AMD GPU.

The HIP forms of the cooperative-matrix fragments keep the mma.sync registers of cuda_mma.slang and exchange operands and
accumulators with the layout of RDNA's WMMA instructions through ds_bpermute. This script mirrors the index formulas of the
C++ prelude in hip_wmma.slang (sl_woperand, sl_wacc_in, sl_wacc_out) on 32 simulated lanes, multiplies with the WMMA register
layouts documented there (gfx11 and gfx12), and checks that the result in the mma.sync layout equals A * B + C. It checks the
index algebra only: the hardware layouts themselves need an AMD GPU. Keep it in step with hip_wmma.slang.

    python3 tools/hip/wmma_exchange_check.py
"""
import random
random.seed(1)

def rand16(): return [[random.randint(-3, 3) for _ in range(16)] for _ in range(16)]

def mul_add(A, B, C): return [[sum(A[r][k] * B[k][c] for k in range(16)) + C[r][c] for c in range(16)] for r in range(16)]
def swap12(x): return (x & 1) | ((x & 2) << 1) | ((x & 4) >> 1)
def bperm(vals, src): return [vals[src[l]] for l in range(32)]
def wreg(B, xh, wh): return 2*xh+wh if B else xh+2*wh

def operand(gfx11, B, r):  # r[lane] = the 4 registers of the fragment
    o = [[None]*(8 if gfx11 else 4) for _ in range(32)]
    if gfx11:
        t = [[None]*8 for _ in range(32)]
        for i in range(8):
            send = [r[l][wreg(B, ((l&3) ^ i) & 1, i >> 2)] for l in range(32)]
            src = []
            for l in range(32):
                x = l & 15; k = x >> 3; w = i ^ k; src.append(4*(x&7) + (w&3))
            got = bperm(send, src)
            for l in range(32): t[l][i] = got[l]
        for l in range(32):
            k = (l & 15) >> 3
            for w in range(8): o[l][w] = t[l][w ^ 1] if k else t[l][w]
    else:
        t = [[None]*4 for _ in range(32)]
        for i in range(4):
            send = []
            for l in range(32):
                kk = i ^ (l & 3); send.append(r[l][wreg(B, kk & 1, kk >> 1)])
            src = []
            for l in range(32):
                x = l & 15; k = (x >> 3) + 2*(l >> 4); src.append(4*(x&7) + (i ^ k))
            got = bperm(send, src)
            for l in range(32): t[l][i] = got[l]
        for l in range(32):
            x = l & 15; k = (x >> 3) + 2*(l >> 4)
            for w in range(4): o[l][w] = t[l][w ^ k]
    return o

def acc_e(gfx11, l): j = l & 15; return (j&1) + 2*(j>>3) + (0 if gfx11 else 4*(l>>4))
def acc_z(gfx11, l): return l >> 3 if gfx11 else l >> 2

def acc_in(gfx11, m):
    c = [[None]*8 for _ in range(32)]; t = [[None]*8 for _ in range(32)]
    for i in range(8):
        send = []; src = []
        for l in range(32):
            ms = [m[l][swap12(y)] for y in range(8)]
            send.append(ms[i ^ acc_z(gfx11, l)])
            j = l & 15; h = l >> 4; q = (j & 7) >> 1; v = i ^ acc_e(gfx11, l)
            src.append(4*(2*(v&3)+h)+q if gfx11 else 4*v+q)
        got = bperm(send, src)
        for l in range(32): t[l][i] = got[l]
    for l in range(32):
        for v in range(8): c[l][v] = t[l][v ^ acc_e(gfx11, l)]
    return c

def acc_out(gfx11, c):
    m = [[None]*8 for _ in range(32)]; t = [[None]*8 for _ in range(32)]
    for i in range(8):
        send = []; src = []
        for l in range(32):
            ez = i ^ acc_z(gfx11, l)
            half = (l >> 2) & 1 if gfx11 else ez >> 2
            src.append(2*(l&3) + (ez&1) + 8*((ez>>1)&1) + 16*half)
            send.append(c[l][i ^ acc_e(gfx11, l)])
        got = bperm(send, src)
        for l in range(32): t[l][i] = got[l]
    for l in range(32):
        for x in range(8): m[l][x] = t[l][swap12(x) ^ acc_z(gfx11, l)]
    return m

# mma.sync layouts: operand word w of line x (A row / B column), accumulator element (R, C).
def mma_operand(B, M):  # M[x][w] -> registers per lane
    r = [[None]*4 for _ in range(32)]
    for x in range(16):
        for w in range(8):
            r[4*(x&7) + (w&3)][wreg(B, x >> 3, w >> 2)] = M[x][w]
    return r
def mma_acc(D):
    m = [[None]*8 for _ in range(32)]
    for R in range(16):
        for C in range(16):
            m[4*(R&7) + ((C&7)>>1)][4*(C>>3) + (C&1) + 2*(R>>3)] = D[R][C]
    return m

for gfx11 in (True, False):
    A = rand16(); Bm = rand16(); C = rand16()
    # words: A[x][w] = (A[x][2w], A[x][2w+1]); B word w of column x = (B[2w][x], B[2w+1][x])
    Aw = [[(A[x][2*w], A[x][2*w+1]) for w in range(8)] for x in range(16)]
    Bw = [[(Bm[2*w][x], Bm[2*w+1][x]) for w in range(8)] for x in range(16)]
    ao = operand(gfx11, False, mma_operand(False, Aw)); bo = operand(gfx11, True, mma_operand(True, Bw))
    cw = acc_in(gfx11, mma_acc(C))
    # WMMA per the documented layouts: lane l holds A row l % 16 and B column l % 16 (gfx12: half the K words per lane half),
    # the accumulator column l % 16, slot v row 2 v + h (gfx11) / v + 8 h (gfx12).
    Dw = [[None]*8 for _ in range(32)]
    for l in range(32):
        j = l & 15; h = l >> 4
        for v in range(8):
            R = 2*v + h if gfx11 else v + 8*h
            assert cw[l][v] == C[R][j], ("acc_in", gfx11, l, v)
            acc = cw[l][v]
            # gfx11: a lane holds all 8 K words; gfx12: lane half h holds words 4 h .. 4 h + 3
            tot = 0
            for hh in ([0] if gfx11 else [0, 1]):
                la = R + 16*hh; lb = j + 16*hh
                for s in range(len(ao[la])):
                    tot += sum(p*q for p, q in zip(ao[la][s], bo[lb][s]))
            Dw[l][v] = acc + tot
    # the operand words each lane holds
    for l in range(32):
        x = l & 15; h = l >> 4
        ws = range(8) if gfx11 else range(4*h, 4*h+4)
        assert [tuple(a) for a in ao[l]] == [Aw[x][w] for w in ws], ("A", gfx11, l)
        assert [tuple(b) for b in bo[l]] == [Bw[x][w] for w in ws], ("B", gfx11, l)
    m = acc_out(gfx11, Dw)
    ref = mul_add(A, Bm, C)
    assert m == mma_acc(ref), ("acc_out", gfx11)
    print("gfx11" if gfx11 else "gfx12", "exchange OK")
