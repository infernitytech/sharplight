#!/usr/bin/env python3
"""Checks the register exchange of hip_mfma.slang (#2392) without an AMD GPU.

On CDNA (wave64) the kernels run as two logical 32-lane warps per wavefront, each owning cooperative-matrix fragments in the
mma.sync registers of cuda_mma.slang. hip_mfma.slang multiplies both warps' products with two 16x16x16 MFMAs when the whole
wavefront is active, exchanging operands and accumulators across the 64 lanes with ds_bpermute, and multiplies half-locally on the
vector ALU otherwise. This script mirrors the index formulas of its C++ prelude (sl_moperand, sl_macc_in, sl_macc_out, sl_mlocal)
on 64 simulated lanes, multiplies with the MFMA register layouts documented there, and checks that each half's result in the
mma.sync layout equals its own A * B + C. It also checks the bpermute rule the exchange relies on: in every round, all lanes reading
one source want the value that source sends. It checks the index algebra only: the hardware layouts need an AMD Instinct GPU.
Keep it in step with hip_mfma.slang.

    python3 tools/hip/mfma_exchange_check.py
"""
import random
random.seed(2392)

def rand16(): return [[random.randint(-3, 3) for _ in range(16)] for _ in range(16)]
def mul_add(A, B, C): return [[sum(A[r][k] * B[k][c] for k in range(16)) + C[r][c] for c in range(16)] for r in range(16)]
def sel(v, i): return v[i]

def bperm(send, src):
    """One ds_bpermute round over 64 lanes: lane l gets send[src[l]]."""
    return [send[src[l]] for l in range(64)]

# mma.sync layouts within a 32-lane half: operand word w of line x (A row / B column), accumulator element (R, C).
def wreg(B, xh, wh): return 2*xh + wh if B else xh + 2*wh
def mma_operand(B, M):
    r = [[None]*4 for _ in range(32)]
    for x in range(16):
        for w in range(8):
            r[4*(x & 7) + (w & 3)][wreg(B, x >> 3, w >> 2)] = M[x][w]
    return r
def mma_acc(D):
    m = [[None]*8 for _ in range(32)]
    for R in range(16):
        for C in range(16):
            m[4*(R & 7) + ((C & 7) >> 1)][4*(C >> 3) + (C & 1) + 2*(R >> 3)] = D[R][C]
    return m

# --- sl_moperand ---
def operand(B, r):  # r[lane 0..63] = 4 registers; returns o[lane][h'][s]
    t = [[None]*4 for _ in range(64)]
    for i in range(4):
        send = []; src = []
        for L in range(64):
            H = L >> 5; x = L & 15; q = (L >> 4) & 3; k = x >> 3
            hh = H ^ (i & 1); s = i >> 1
            send.append(r[L][2*hh + s if B else hh + 2*s])
            src.append(32*(k ^ (i & 1)) + 4*(x & 7) + q)
        got = bperm(send, src)
        for L in range(64): t[L][i] = got[L]
    o = []
    for L in range(64):
        k = (L & 15) >> 3
        o.append([[t[L][2*s + 1] if (h ^ k) else t[L][2*s] for s in range(2)] for h in range(2)])
    return o

def mreg(e): return (e & 1) + 4*((e >> 1) & 1) + 2*(e >> 2)

# --- sl_macc_in ---
def acc_in(m):
    t = [[None]*8 for _ in range(64)]
    for i in range(8):
        send = []; src = []
        for L in range(64):
            C = L & 15; p = L >> 4
            key = (C & 1) + 2*(C >> 3) + 4*(p >> 1); us = ((L >> 2) & 3) + 4*(L >> 5)
            u = i ^ key
            src.append(32*(u >> 2) + 16*(p & 1) + 4*(u & 3) + ((C >> 1) & 3))
            send.append(m[L][mreg(i ^ us)])
        got = bperm(send, src)
        for L in range(64): t[L][i] = got[L]
    c = []
    for L in range(64):
        C = L & 15; p = L >> 4; key = (C & 1) + 2*(C >> 3) + 4*(p >> 1)
        c.append([t[L][u ^ key] for u in range(8)])
    return c

# --- sl_macc_out ---
def acc_out(d):
    t = [[None]*8 for _ in range(64)]
    for i in range(8):
        send = []; src = []
        for L in range(64):
            g = (L >> 2) & 7; c = L & 3; key = (g & 3) + 4*(L >> 5)
            ts = (L & 1) + 2*((L >> 3) & 1) + 4*(L >> 5)
            tt = i ^ key; cb = tt & 1; ct = (tt >> 1) & 1; rh = tt >> 2
            src.append(8*ct + 2*c + cb + 16*(2*rh + (g >> 2)))
            send.append(d[L][i ^ ts])
        got = bperm(send, src)
        for L in range(64): t[L][i] = got[L]
    m = []
    for L in range(64):
        g = (L >> 2) & 7; key = (g & 3) + 4*(L >> 5); row = [None]*8
        for tt in range(8):
            cb = tt & 1; ct = (tt >> 1) & 1; rh = tt >> 2
            row[4*ct + cb + 2*rh] = t[L][tt ^ key]
        m.append(row)
    return m

# --- sl_mlocal: returns the A rows / B columns each lane gathers (the sums are plain arithmetic) ---
def local_gather(a, b):
    aw = [[[None]*8 for _ in range(2)] for _ in range(64)]
    bw = [[[None]*8 for _ in range(4)] for _ in range(64)]
    for j in range(4):
        for wq in range(4):
            got = bperm([a[L][j] for L in range(64)], [(L & 32) + 4*((L >> 2) & 7) + wq for L in range(64)])
            for L in range(64): aw[L][j & 1][wq + 4*(j >> 1)] = got[L]
    for cb in range(2):
        for j in range(4):
            for wq in range(4):
                got = bperm([b[L][j] for L in range(64)], [(L & 32) + 4*(2*(L & 3) + cb) + wq for L in range(64)])
                for L in range(64): bw[L][cb + 2*(j >> 1)][wq + 4*(j & 1)] = got[L]
    return aw, bw

def check():
    A = [rand16() for _ in range(2)]; Bm = [rand16() for _ in range(2)]; C = [rand16() for _ in range(2)]
    # words: A word w of row x = (A[x][2w], A[x][2w+1]); B word w of column x = (B[2w][x], B[2w+1][x])
    Aw = [[[(A[h][x][2*w], A[h][x][2*w+1]) for w in range(8)] for x in range(16)] for h in range(2)]
    Bw = [[[(Bm[h][2*w][x], Bm[h][2*w+1][x]) for w in range(8)] for x in range(16)] for h in range(2)]
    a = mma_operand(False, Aw[0]) + mma_operand(False, Aw[1])
    b = mma_operand(True, Bw[0]) + mma_operand(True, Bw[1])
    m = mma_acc(C[0]) + mma_acc(C[1])

    ao = operand(False, a); bo = operand(True, b)
    # MFMA operand layout: lane L holds line L % 16, quarter q = L / 16; slot s = word q + 4 s.
    for L in range(64):
        x = L & 15; q = L >> 4
        for h in range(2):
            assert [tuple(ao[L][h][s]) for s in range(2)] == [Aw[h][x][q + 4*s] for s in range(2)], ("A", L, h)
            assert [tuple(bo[L][h][s]) for s in range(2)] == [Bw[h][x][q + 4*s] for s in range(2)], ("B", L, h)
    cw = acc_in(m)
    # MFMA accumulator layout: lane L holds column L % 16, register r row 4 (L / 16) + r; cw[4 h + r] is MFMA h's.
    for L in range(64):
        for h in range(2):
            for r in range(4):
                assert cw[L][4*h + r] == C[h][4*(L >> 4) + r][L & 15], ("acc_in", L, h, r)
    d = [[None]*8 for _ in range(64)]
    for h in range(2):
        for L in range(64):
            col = L & 15
            for r in range(4):
                row = 4*(L >> 4) + r
                tot = cw[L][4*h + r]
                for Lk in range(64):  # every lane of the wavefront contributes its K slots
                    if (Lk & 15) == row:
                        for s in range(2):
                            Lb = (Lk >> 4)*16 + col
                            tot += sum(p*q for p, q in zip(ao[Lk][h][s], bo[Lb][h][s]))
                d[L][4*h + r] = tot
    out = acc_out(d)
    for h in range(2):
        assert out[32*h:32*h + 32] == mma_acc(mul_add(A[h], Bm[h], C[h])), ("acc_out", h)
    print("MFMA pair exchange OK (two independent halves)")

    aw, bw = local_gather(a, b)
    for L in range(64):
        h = L >> 5; g = (L >> 2) & 7; c = L & 3
        for rh in range(2):
            assert [tuple(v) for v in aw[L][rh]] == Aw[h][g + 8*rh], ("local A", L, rh)
        for col in range(4):
            cb = col & 1; ct = col >> 1
            assert [tuple(v) for v in bw[L][col]] == Bw[h][2*c + cb + 8*ct], ("local B", L, col)
    # the sums of sl_mlocal into mma.sync register 4 ct + cb + 2 rh
    for h in range(2):
        ref = mma_acc(mul_add(A[h], Bm[h], C[h]))
        for l in range(32):
            L = 32*h + l; res = list(m[L])
            for rh in range(2):
                for col in range(4):
                    reg = 4*(col >> 1) + (col & 1) + 2*rh
                    res[reg] += sum(sum(p*q for p, q in zip(aw[L][rh][w], bw[L][col][w])) for w in range(8))
            assert res == ref[l], ("local", L)
    print("half-local product OK")

def check_rounds():
    """Every lane reading one source in a round wants the value that source sends (the source picks it from its own lane id)."""
    for B in (False, True):
        for i in range(4):
            want = {}
            for L in range(64):
                x = L & 15; q = (L >> 4) & 3; k = x >> 3; h = k ^ (i & 1); s = i >> 1
                src = 32*h + 4*(x & 7) + q; w = q + 4*s
                reg = wreg(B, x >> 3, w >> 2)  # the register of word w of line x in the mma.sync layout
                assert want.setdefault(src, reg) == reg, ("operand conflict", B, i, src)
                H = src >> 5; hh = H ^ (i & 1)
                assert reg == (2*hh + s if B else hh + 2*s), ("operand send", B, i, L)
    print("bpermute rounds conflict-free")

check_rounds()
check()
