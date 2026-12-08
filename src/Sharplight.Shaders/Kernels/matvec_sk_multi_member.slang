// One member of matvec_sk_multi (matmul.slang), included once per member inside its workgroup-uniform branch with
// MVM_SGN (subgroups per team: the member's own MV_SK_SG), MVM_RN (rows per team: its MV_SK_ROWS), MVM_NM (its output rows), MVM_YS (its output row stride, Y_STRIDE), MVM_W (its weight rows), MVM_Y (its output) and MVM_WGI (the
// workgroup's index within the member) defined. A workgroup of 8 subgroups runs 8 / MVM_SGN teams; each team computes MVM_RN rows
// exactly as one workgroup of the member's own matvec_sk launch: thread t of the team adds the steps t, t + 32 * MVM_SGN, ... in
// order (by the explicit fma chain, as MV_FMA_CHAIN), then the subgroup sums and the team's partials are added in the same order, so every output equals that launch's.
// MULTI_BIAS: MVM_B (its bias row) is added to each sum, as in the member's fused-bias matvec_sk launch.
// MV_COLS > 1 (row-invariant buckets): each loaded weight step is applied to every row of x in turn, as in matvec_sk.
{
    const uint teams = 8 / MVM_SGN;
    const uint team = sg / MVM_SGN, ts = sg % MVM_SGN, tt = tid % (SG * MVM_SGN);
    const uint row0 = (MVM_WGI * teams + team) * MVM_RN;
    float acc[MVM_RN][MV_COLS];
    [ForceUnroll] for (int r = 0; r < MVM_RN; r++) [ForceUnroll] for (int c = 0; c < MV_COLS; c++) acc[r][c] = 0;
    [unroll(MV_UNROLL)]
    for (uint u = tt; u < K / (8 * MV_STEP_GROUPS); u += SG * MVM_SGN)
    {
        float w[MVM_RN][MV_STEP_GROUPS][8];
        float ws[MVM_RN][MV_STEP_GROUPS];
        float wm[MVM_RN][MV_STEP_GROUPS];
        [ForceUnroll]
        for (int r = 0; r < MVM_RN; r++)
        {
            // Rows past the member's last (a partial team or workgroup) read its last row; their sums are not stored.
            load_step(MVM_W, ROW_BYTES, min(row0 + r, uint(MVM_NM) - 1), u, w[r], ws[r], wm[r]);
        }
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            if (MV_COLS == 1 || c < p.T)
            {
#if MV_STEP_OFFSET
                float sx[MV_STEP_GROUPS];
#endif
                [ForceUnroll]
                for (int i = 0; i < MV_STEP_GROUPS; i++)
                {
                    float4* xp = (float4*)(p.x + uint64_t(c) * X_STRIDE + step_x(u, i));
                    float4 a = MV_F4(xp), b = MV_F4(xp + 1);
#if MV_STEP_OFFSET
                    sx[i] = mv_sum8(a, b);
#endif
                    [ForceUnroll]
                    for (int r = 0; r < MVM_RN; r++)
                    {
                        acc[r][c] = mv_step_add(acc[r][c], ws[r][i], dot8_chain(w[r][i], a, b));
                    }
                }
#if MV_STEP_OFFSET
                [ForceUnroll] for (int r = 0; r < MVM_RN; r++) acc[r][c] = mv_step_offset(acc[r][c], wm[r], sx);
#endif
            }
        }
    }
#if SG == 32 && defined(MV_XSUM) && MV_XSUM && (!SL_TARGET_CUDA || MVM_RN * MV_COLS >= 2) && MVM_RN * MV_COLS <= 32 \
    && ((MVM_RN * MV_COLS) & (MVM_RN * MV_COLS - 1)) == 0
    // One transposed butterfly for the member's MVM_RN x MV_COLS sums, bit-identical to a WaveActiveSum each (mv_wave_sums, as in matvec_sk).
    {
        float xs[MVM_RN * MV_COLS];
        [ForceUnroll] for (int r = 0; r < MVM_RN; r++) [ForceUnroll] for (int c = 0; c < MV_COLS; c++) xs[r * MV_COLS + c] = acc[r][c];
        uint xi = mv_wave_sums<MVM_RN * MV_COLS>(xs, lane);
        if (MV_XSUM_HOLDER(lane, MVM_RN * MV_COLS)) skPartM[(team * MVM_RN * MV_COLS + xi) * MVM_SGN + ts] = xs[0];
    }
#else
    [ForceUnroll]
    for (int r = 0; r < MVM_RN; r++)
    {
        [ForceUnroll]
        for (int c = 0; c < MV_COLS; c++)
        {
            float s = MV_SUM(acc[r][c], lane);
            if (lane == 0) skPartM[((team * MVM_RN + r) * MV_COLS + c) * MVM_SGN + ts] = s;
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    if (tid < teams * MVM_RN * MV_COLS)
    {
        uint t2 = tid / (MVM_RN * MV_COLS), r = tid / MV_COLS % MVM_RN, c = tid % MV_COLS, row = (MVM_WGI * teams + t2) * MVM_RN + r;
        if (row < MVM_NM && (MV_COLS == 1 || c < p.T))
        {
            float s = 0;
            [ForceUnroll] for (int i = 0; i < MVM_SGN; i++) s += skPartM[((t2 * MVM_RN + r) * MV_COLS + c) * MVM_SGN + i];
#if MULTI_BIAS
            s = s + MVM_B[row];   // as the member's fused-bias launch (matvec_sk with BIAS) adds it
#endif
            MVM_Y[uint64_t(c) * MVM_YS + row] = s;
        }
    }
}
#undef MVM_SGN
#undef MVM_RN
#undef MVM_NM
#undef MVM_YS
#undef MVM_B
#undef MVM_W
#undef MVM_Y
#undef MVM_WGI
