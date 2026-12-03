// One member of mmvq_multi (mmvq.slang), included once per member inside its workgroup-uniform branch with MQM_SGN (subgroups per
// row: the member's own MQ_SG), MQM_NM (its output rows), MQM_YS (its output row stride), MQM_W (its weight rows), MQM_Y (its output)
// and MQM_WGI (the workgroup's index within the member) defined. A workgroup of MQ_SG subgroups runs MQ_SG / MQM_SGN row teams; each
// team computes one row exactly as a workgroup of the member's own mmvq launch (MQ_ROWS 1, MQ_LPR == SG): thread t of the team adds
// the chunks t, t + SG * MQM_SGN, ... in order (by the explicit chunk sum of MQ_FMA_CHAIN), then the subgroup sums and, with several
// subgroups, the team's partials in subgroup order, so every output equals that launch's.
{
    const uint teams = MQ_SG / MQM_SGN;
    const uint team = sg / MQM_SGN;
    const uint tt = tid % (SG * MQM_SGN);
    const uint row0 = MQM_WGI * teams + team;
    float acc[MQ_COLS];
    [ForceUnroll] for (int i = 0; i < MQ_COLS; i++) acc[i] = 0;

    [unroll(MQ_UNROLL)]
    for (uint ch = tt; ch < CHUNKS; ch += SG * MQM_SGN)
    {
        // Rows past the member's last (a partial workgroup) read its last row; their sums are not stored.
        WChunk wc = load_chunk(MQM_W, min(row0, uint(MQM_NM - 1)), ch);
        // Columns past T (bucket padding) recompute the last row, as in mmvq.
        [ForceUnroll]
        for (int c = 0; c < MQ_COLS; c++)
        {
            uint col = min(uint(c), p.T - 1);
            XChunk xc = load_xchunk(p.xq + uint64_t(col) * QROW, ch);
            acc[c] = add_chunk(acc[c], wc, xc, ch);
        }
    }

#if MQM_SGN > 1
    [ForceUnroll]
    for (int i = 0; i < MQ_COLS; i++)
    {
        float s = WaveActiveSum(acc[i]);
        if (lane == 0) mqPart[sg][i] = s;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tt < MQ_COLS)
    {
        uint c = tt;
        if (c < p.T && row0 < MQM_NM)
        {
            float s = 0;
            [ForceUnroll] for (int g = 0; g < MQM_SGN; g++) s += mqPart[team * MQM_SGN + g][c];
            MQM_Y[uint64_t(c) * MQM_YS + row0] = s;
        }
    }
#else
    [ForceUnroll]
    for (int i = 0; i < MQ_COLS; i++)
    {
        float s = WaveActiveSum(acc[i]);
        if (lane == 0 && uint(i) < p.T && row0 < MQM_NM) MQM_Y[uint64_t(i) * MQM_YS + row0] = s;
    }
#endif
}
#undef MQM_SGN
#undef MQM_NM
#undef MQM_YS
#undef MQM_W
#undef MQM_Y
#undef MQM_WGI
