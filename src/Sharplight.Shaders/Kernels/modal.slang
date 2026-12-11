// Modal (diagonal complex) linear recurrence (ModalScan op; StripedHyena / Evo 1's long convolution in modal form).
// Per token t, channel c and pole n: S[c,n] = p[c,n]·S[c,n] + x[t,c] (complex), y[t,c] = Σₙ Re(r[c,n]·S[c,n]).
// x [T, C] (row stride XS, unit channel stride); poles / residues [C, N, 2] f32 (re, im); state [C, N, 2] f32 (MULTI_SEQ: [S, C, N, 2], grid z = run
// of the [U, 4] runs table, a run at position 0 starts from zero state); y dense [T, C].
// One thread per channel (its N poles, residues and states in registers), CPW channels per workgroup, sequential over the run's tokens. The
// recurrence is a few FMAs per token, so the scan is bound by the latency of the x loads: they are issued TB tokens at a time. (Spreading a
// channel's poles over subgroup lanes measured slower on CUDA, #1864: Slang tracks the active mask around every branch of a shuffling kernel.)
// ROLLBACK, KR, RW: rollback form (see recurrent.slang); record row: x [C] (RW == C). SNAPSHOT: as recurrent.slang.
// Macros: C, N, XS, CPW, TB, MULTI_SEQ, ROLLBACK, KR, RW, SNAPSHOT.
#ifndef ROLLBACK
#define ROLLBACK 0
#endif
#ifndef SNAPSHOT
#define SNAPSHOT 0
#endif
#ifndef TB
#define TB 16
#endif

#ifdef KERNEL_MODAL_SCAN
struct ModalParams
{
    float* x;
    float* poles;
    float* residues;
    float* state;
    float* y;
#if MULTI_SEQ
    int* runs;
#endif
#if ROLLBACK
    int* commits;
    float* records;
#endif
#if SNAPSHOT
    int* snaps;
#endif
    uint T;
};

void modal_store(float* dst, float sr[N], float si[N])
{
    [ForceUnroll] for (int e = 0; e < N; e++)
    {
        dst[2 * e] = sr[e];
        dst[2 * e + 1] = si[e];
    }
}

[shader("compute")]
[numthreads(CPW, 1, 1)]
void modal_scan(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uniform ModalParams p)
{
    uint c = gid.x * CPW + ltid.x;
    if (c >= C) return;
#if MULTI_SEQ
    int4 run = int4(p.runs[gid.z * 4], p.runs[gid.z * 4 + 1], p.runs[gid.z * 4 + 2], p.runs[gid.z * 4 + 3]);
    float* st = p.state + (uint64_t(run.x) * C + c) * (N * 2);
    uint tBeg = uint(run.y), tEnd = uint(run.y + run.z);
    bool fresh = run.w == 0;   // a sequence starting at position 0 starts from zero state
#else
    float* st = p.state + uint64_t(c) * (N * 2);
    uint tBeg = 0, tEnd = p.T;
    bool fresh = false;
#endif
    float pr[N], pi[N], rr[N], ri[N], sr[N], si[N];
    [ForceUnroll] for (int e = 0; e < N; e++)
    {
        uint k = (c * N + e) * 2;
        pr[e] = p.poles[k];
        pi[e] = p.poles[k + 1];
        rr[e] = p.residues[k];
        ri[e] = p.residues[k + 1];
        sr[e] = fresh ? 0.0 : st[2 * e];
        si[e] = fresh ? 0.0 : st[2 * e + 1];
    }
#if ROLLBACK
    // Committed rows of the slot's last tentative run come first from the read bank (state update only, no outputs); a tentative run
    // then stores the state as it is after the replay, records its own x rows into the other bank and leaves the state unchanged by them.
    int4 cm = int4(p.commits[gid.z * 4], p.commits[gid.z * 4 + 1], p.commits[gid.z * 4 + 2], p.commits[gid.z * 4 + 3]);
    bool tentative = cm.z != 0;
    float* recIn = p.records + (uint64_t(run.x) * 2 + uint(cm.y)) * KR * RW + c;
    float* recOut = p.records + (uint64_t(run.x) * 2 + uint(1 - cm.y)) * KR * RW + c;
    uint replay = fresh ? 0u : uint(cm.x);
    for (uint r = 0; r < replay; r++)
    {
        float xv = recIn[uint64_t(r) * RW];
        [ForceUnroll] for (int e = 0; e < N; e++)
        {
            float re = fma(pr[e], sr[e], fma(-pi[e], si[e], xv));
            float im = fma(pr[e], si[e], pi[e] * sr[e]);
            sr[e] = re;
            si[e] = im;
        }
    }
    if (tentative) modal_store(st, sr, si);
#else
    const bool tentative = false;
#endif
#if SNAPSHOT
    int snapK = tentative ? 0 : p.snaps[gid.z * 4], snapK2 = tentative ? 0 : p.snaps[gid.z * 4 + 2];
    float* snapSt = p.state + (uint64_t(p.snaps[gid.z * 4 + 1]) * C + c) * (N * 2);
    float* snapSt2 = p.state + (uint64_t(p.snaps[gid.z * 4 + 3]) * C + c) * (N * 2);
#endif

    for (uint t0 = tBeg; t0 < tEnd; t0 += TB)
    {
        uint nt = min(uint(TB), tEnd - t0);
        float xs[TB];
        [ForceUnroll] for (uint i = 0; i < TB; i++) xs[i] = i < nt ? p.x[uint64_t(t0 + i) * XS + c] : 0.0;
        [ForceUnroll] for (uint i = 0; i < TB; i++)
        {
            if (i < nt)
            {
                uint t = t0 + i;
                float xv = xs[i];
#if ROLLBACK
                if (tentative) recOut[uint64_t(t - tBeg) * RW] = xv;
#endif
                float acc = 0;
                [ForceUnroll] for (int e = 0; e < N; e++)
                {
                    float re = fma(pr[e], sr[e], fma(-pi[e], si[e], xv));
                    float im = fma(pr[e], si[e], pi[e] * sr[e]);
                    sr[e] = re;
                    si[e] = im;
                    acc = fma(rr[e], re, fma(-ri[e], im, acc));
                }
                p.y[uint64_t(t) * C + c] = acc;
#if SNAPSHOT
                if (snapK > 0 && t + 1 == tBeg + uint(snapK))
                {
                    modal_store(snapSt, sr, si);
                }
                if (snapK2 > 0 && t + 1 == tBeg + uint(snapK2))
                {
                    modal_store(snapSt2, sr, si);
                }
#endif
            }
        }
    }
    if (!tentative) modal_store(st, sr, si);
}
#endif
