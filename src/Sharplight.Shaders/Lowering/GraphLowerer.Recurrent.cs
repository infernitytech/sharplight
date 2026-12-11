using Sharplight.Runtime;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Rows of a sequence from which the causal conv1d runs token-parallel (shorter runs walk their tokens).</summary>
    private const int Conv1dParallelMinRows = 16;

    /// <summary>The arrival counters of <see cref="ConvArrivals"/>.</summary>
    private BufferDecl? _convArrivals;

    // ---- recurrent ---------------------------------------------------------------------------
    /// <summary>
    /// Window pooling (WindowPool, kernels in window_pool.slang): the pooled windows of the rows that close one, then the ring update with the
    /// last rows of every run (a separate launch: the pooling reads the ring rows of earlier passes).
    /// </summary>
    private void LowerWindowPool(Node n)
    {
        var values = EnsureDense(AsF32(Ref(n.Inputs[0]), "pool-values"), "pool-values");
        var scores = EnsureDense(AsF32(Ref(n.Inputs[1]), "pool-scores"), "pool-scores");
        var bias = EnsureDense(AsF32(Ref(n.Inputs[2]), "pool-bias"), "pool-bias");
        var positions = Ref(n.Inputs[3]);
        var ring = Ref(n.Inputs[4]);
        var seq = n.Inputs.Length > 5 ? DenseInput(n.Inputs[5], "seq-rows") : null;
        var runs = n.Inputs.Length > 6 ? DenseInput(n.Inputs[6], "seq-runs") : null;
        if (ring.Type != DataType.F32)
        {
            throw new NotSupportedException("WindowPool: the ring state must be f32.");
        }

        var y = Produce(n.Output);
        long ratio = n.Attributes.Get("ratio", 1L);
        bool overlap = n.Attributes.Get("overlap", false);
        long c = values.Shape[1];
        long oc = overlap ? c / 2 : c;
        long ringRows = overlap ? 2 * ratio : ratio;
        var macros = Macros([("C", c), ("OC", oc), ("RATIO", ratio), ("OVERLAP", overlap), ("P", ringRows), ("PS", positions.Strides[0]),
            ("MULTI_SEQ", seq is not null)]);
        KernelArg[] args = [Pointer(values), Pointer(scores), Pointer(bias), Pointer(positions), Pointer(ring), Pointer(y), .. SeqArgs(seq, runs),
            TokenArg(values), runs is null ? new UIntArg(1) : TokenArg(runs)];
        TensorRef[] reads = [values, scores, bias, positions, ring, .. PresentTables(seq, runs)];
        Emit($"window_pool {n.Output.Name}", [n],
            [Always(Lib("window_pool.slang", "window_pool", macros), b => new Grid(Grid.Div(Rows(b, values) * oc, 128)))], args, reads, [y]);
        Emit($"window_pool ring {n.Output.Name}", [n],
            [Always(Lib("window_pool.slang", "window_pool_ring", macros), b => new Grid(Grid.Div(ringRows * c, 128), runs is null ? 1u : (uint)Rows(b, runs)))],
            args, [values, scores, bias, positions, .. PresentTables(seq, runs)], [ring]);
    }

    private void LowerConv(Node n)
    {
        var x = Ref(n.Inputs[0]);
        var w = Ref(n.Inputs[1]);
        var st = Ref(n.Inputs[2]);
        if (x.Rank != 2 || x.Strides[1] != 1)
        {
            x = DenseTemp(x, "conv");
        }

        if (w.Type != DataType.F32)
        {
            throw new NotSupportedException("conv weight must be f32");
        }

        var y = Produce(n.Output);
        long C = x.Shape[1];
        long KS = w.Shape[1];
        // Optional bias (attribute "bias", or a non-i32 input 3) and, in the multi-sequence form, the trailing i32 sequence-runs table.
        bool hasBias = n.Attributes.Get("bias", false) || (n.Inputs.Length > 3 && n.Inputs[3].Type != DataType.I32);
        TensorRef? cb = hasBias ? Ref(n.Inputs[3]) : null;
        var runs = RecurrentRuns(n, hasBias ? 4 : 3);
        var (commits, records, rollback) = RollbackBindings(n);
        var (snaps, snapshot) = SnapshotBindings(n);
        int tok = Math.Max(1, DiagnosticSwitches.Conv1dTokens);
        bool parallelForm = DiagnosticSwitches.Conv1dParallel;
        // Rollback form: the walk replays every run's committed rows and serves the short runs (recording tentative ones); runs
        // long enough for the token-parallel kernels, and longer than any tentative run, are then computed by those.
        int parallelMin = records is null ? Conv1dParallelMinRows : Math.Max(Conv1dParallelMinRows, (int)records.Shape[2] + 1);
        var macros = Macros([("C", C), ("KS", KS), ("XS", x.Strides[0]), ("ACT_SILU", n.Attributes.Get("activation", "none") == "silu"),
            ("HAS_BIAS", cb is not null), ("MULTI_SEQ", runs is not null), ("TOK", tok), .. rollback, .. snapshot,
            ("PAR_MIN", records is not null && parallelForm ? parallelMin : 0), ("CONV_SUBGROUP", _opt.Has(DeviceFeatures.SubgroupOps))]);
        // A 16-bit window (#2313): every conv kernel rounds its x loads to the state format (recurrent.slang). f32 adds no macro, so the
        // f32 kernels keep their cache keys.
        if (RecurrentStateFormat(st.Type) is int stateFormat and not 0)
        {
            macros["STATE_FMT"] = stateFormat.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        // The q / k planes of the chunked delta rule this conv feeds, written by the token-parallel kernel (#1117).
        var qkPlanes = records is null && parallelForm ? ConvQkPlanes(n, y) : null;
        if (qkPlanes is { } fused)
        {
            foreach (var (key, value) in fused.Macros)
            {
                macros[key] = value;
            }
        }

        // v as bf16 at prefill sizes under MatrixPrecision.Reduced (#1248): every conv kernel of every form stores it so.
        foreach (var (key, value) in ConvValueBf16(n, y))
        {
            macros[key] = value;
        }

        // x as bf16 at prefill sizes under MatrixPrecision.Reduced (#1305): every conv kernel of every form loads it so.
        foreach (var (key, value) in ConvInputBf16(n, x))
        {
            macros[key] = value;
        }

        // conv1d_tokens writes the new states itself (#1927; multi-sequence form, TOK >= KS - 1, KS <= 16 (not #1955's CONV_STATE_LOADS
        // tap loop), not the q / k planes form): the block
        // holding a run's first KS - 1 rows, or for a run straddling a block boundary the second of the two blocks to arrive at the
        // boundary's counter (one per boundary and 128-channel workgroup; the binding is in every conv kernel's parameters, CONV_ARRIVALS).
        // The planes form keeps conv1d_state: fused, its launch took 15.9 µs per layer instead of 12.6 + 3.0 on CUDA (RTX 4090; it had
        // 96 registers already), 13.9 instead of 11.0 + 3.3 on Vulkan (benchmarks/1927.md).
        long groups = Grid.Div(C, 128);
        long rowsMax = x.Symbol is null ? x.Shape[0] : Bound(Dim.Sym(x.Symbol));
        var arrivals = runs is not null && parallelForm && tok >= KS - 1 && KS <= 16 && DiagnosticSwitches.Conv1dStateFused
            ? ConvArrivals((Grid.Div(rowsMax, tok) + 2) * groups) : null;
        if (arrivals is not null)
        {
            macros["CONV_ARRIVALS"] = "1";
            macros["CONV_GROUPS"] = groups.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        var k = Lib("recurrent.slang", "conv1d", macros);
        KernelArg[] args = [Pointer(x), Pointer(w), Pointer(st), Pointer(y), Pointer(cb ?? y), .. qkPlanes is { } planeArg ? [Pointer(planeArg.Planes)] : (KernelArg[])[],
            .. SeqArgs(runs, commits, records, snaps), .. arrivals is null ? [] : (KernelArg[])[Pointer(arrivals)], TokenArg(x),
            .. runs is null ? [] : (KernelArg[])[TokenArg(runs)]];
        TensorRef[] reads = [x, w, st, .. cb is null ? [] : (TensorRef[])[cb], .. SequenceTables(runs, commits, records, snaps)];
        TensorRef[] recordWrites = records is null ? [] : [records];
        uint Runs(Bindings b) => runs is null ? 1u : (uint)Rows(b, runs);
        // conv1d_tokens: one block per TOK rows of the batch (multi-sequence blocks look up the run of each row); with the q / k
        // planes DK-wide blocks, over 64 rows more (the planes' zero rows).
        long tokenThreads = qkPlanes is { } t ? t.Q.Shape[2] : 128;
        long extraRows = qkPlanes is null ? 0 : DeltaChunkRows;
        Grid TokenGrid(Bindings b) => new(Grid.Div(C, tokenThreads), Grid.Div(Rows(b, x) + extraRows, tok), 1);
        if (!parallelForm)
        {
            Emit($"conv1d {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div(C, 128), 1, Runs(b)))], args, reads, [y, st, .. recordWrites]);
            return;
        }

        // Prefill: token-parallel outputs, then the state update (a run walks its tokens in turn only for short batches,
        // where the extra launch would cost more than the walk).
        Func<Bindings, bool> parallel = runs is null ? b => Rows(b, x) >= parallelMin : b => Rows(b, x) - Rows(b, runs) + 1 >= parallelMin;
        var state = Lib("recurrent.slang", "conv1d_state", macros);
        // A bf16 v (V16_MIN, #1248) or x (X16_MIN, #1305): one token-parallel kernel per store / load form, so none carries the other's path.
        // With the q / k planes, steps in which no run can reach the chunked delta rule (it serves runs of chunkMin rows on, the same rule
        // as EmitChunkedDeltaRule's) take a form without them (#1910): 128-wide blocks over the batch only, no L2 norms, no plane stores.
        int chunkMin = Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows);
        Func<Bindings, bool> chunkable = qkPlanes is null ? _ => true
            : runs is null ? b => Rows(b, x) >= chunkMin : b => Rows(b, x) - Rows(b, runs) + 1 >= chunkMin;
        Func<Bindings, bool> planesWritten = b => parallel(b) && chunkable(b);
        var tokenMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal);
        if (arrivals is not null)
        {
            tokenMacros["STATE_FUSED"] = "1";
        }

        var plainMacros = qkPlanes is { } withPlanes ? WithoutQkPlanes(tokenMacros, withPlanes.Macros) : tokenMacros;
        Grid PlainGrid(Bindings b) => new(Grid.Div(C, 128), Grid.Div(Rows(b, x), tok), 1);
        TensorRef[] stateWrites = arrivals is null ? [] : [st, arrivals];
        // The q / k planes form on CUDA: conv_tokens_native.cu where it applies (#2312).
        KernelVariant TokenVariant((long From, long To, Dictionary<string, string> Macros) form)
        {
            Func<Bindings, bool> when = b => planesWritten(b) && Rows(b, x) >= form.From && Rows(b, x) < form.To;
            return qkPlanes is not null && ConvTokensNative(form.Macros, x, w, st, y, cb, C, KS, extraRows) is { } native
                ? new KernelVariant(when, native.Kernel, b => native.Grid(Rows(b, x)))
                : new KernelVariant(when, Lib("recurrent.slang", "conv1d_tokens", form.Macros), TokenGrid);
        }

        KernelVariant[] tokenVariants = [.. ConvTokenForms(qkPlanes is null ? tokenMacros : macros).Select(TokenVariant),
            .. qkPlanes is null ? [] : ConvTokenForms(plainMacros).Select(form => new KernelVariant(
                b => parallel(b) && !chunkable(b) && Rows(b, x) >= form.From && Rows(b, x) < form.To, Lib("recurrent.slang", "conv1d_tokens", form.Macros),
                PlainGrid))];

        if (records is not null)
        {
            // The walk first (replay, short runs, records), then the long runs from the replayed state.
            Emit($"conv1d {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div(C, 128), 1, Runs(b)))], args, reads, [y, st, .. recordWrites]);
            Emit($"conv1d {n.Output.Name}", [n], tokenVariants, args, reads, [y, .. stateWrites]);
        }
        else
        {
            TensorRef[] planeWrites = qkPlanes is { } written ? [written.Planes] : [];
            Emit($"conv1d {n.Output.Name}", [n],
                [.. tokenVariants,
                 new KernelVariant(_ => true, k, b => new Grid(Grid.Div(C, 128), 1, Runs(b)))],
                args, reads, [y, st, .. planeWrites, .. arrivals is null ? [] : (TensorRef[])[arrivals]]);
            if (qkPlanes is { } wrote)
            {
                _convQkWritten[wrote.Target.Delta] = (wrote.Q, wrote.K, planesWritten, wrote.Target.SkipF32);
            }
        }

        if (arrivals is null || qkPlanes is not null)
        {
            Func<Bindings, bool> stateLaunch = arrivals is null ? parallel : planesWritten;
            Emit($"conv1d {n.Output.Name}", [n], [new KernelVariant(stateLaunch, state, b => new Grid(Grid.Div(C, 128), 1, Runs(b)))],
                args, reads, [st]);
        }
    }

    /// <summary>
    /// Zeroed arrival counters of conv1d_tokens' fused state writes (#1927), at least <paramref name="counters"/>; one buffer for every
    /// conv (each launch leaves its counters at zero, and the convs of a graph are ordered through it).
    /// </summary>
    private TensorRef ConvArrivals(long counters)
    {
        long bytes = Math.Max(16, counters * 4);
        if (_convArrivals is not { } buffer || buffer.Bytes < bytes)
        {
            buffer = _convArrivals = NewBuffer(BufferKind.Weight, "const:conv-arrivals", bytes, init: new byte[bytes]);
        }

        return new TensorRef(buffer, 0, DataType.U32, [bytes / 4], [1], null);
    }

    /// <summary>
    /// The conv macros without the q / k plane ones (<paramref name="planeMacros"/>): conv1d_tokens then writes only the f32 outputs of every
    /// row. <c>QK_ARG</c> keeps the plane binding in the parameters, which the launches of every form share.
    /// </summary>
    private static Dictionary<string, string> WithoutQkPlanes(Dictionary<string, string> macros, Dictionary<string, string> planeMacros)
    {
        var plain = new Dictionary<string, string>(macros, StringComparer.Ordinal);
        foreach (string key in planeMacros.Keys)
        {
            plain.Remove(key);
        }

        plain["QK_ARG"] = "1";
        return plain;
    }

    /// <summary>
    /// The forms of conv1d_tokens by step rows [<c>From</c>, <c>To</c>): with a bf16 v (<c>V16_MIN</c>) or x (<c>X16_MIN</c>) in
    /// <paramref name="macros"/>, one per interval between their thresholds, each with <c>V16_ALL</c> / <c>X16_ALL</c> where the
    /// interval lies above the threshold and without the macro below it (no runtime branch: it cost ~4 µs on delta_chunk_rows, #1248).
    /// </summary>
    private static List<(long From, long To, Dictionary<string, string> Macros)> ConvTokenForms(Dictionary<string, string> macros)
    {
        (string Min, string All)[] features = [("V16_MIN", "V16_ALL"), ("X16_MIN", "X16_ALL")];
        var mins = features.Where(f => macros.ContainsKey(f.Min))
            .ToDictionary(f => f, f => long.Parse(macros[f.Min], System.Globalization.CultureInfo.InvariantCulture));
        var bounds = mins.Values.Where(v => v > 0).Distinct().Order().ToList();
        var forms = new List<(long, long, Dictionary<string, string>)>();
        long from = 0;
        foreach (long to in bounds.Append(long.MaxValue))
        {
            if (to > from)
            {
                var form = new Dictionary<string, string>(macros, StringComparer.Ordinal);
                foreach (var (f, min) in mins)
                {
                    if (from >= min)
                    {
                        form[f.All] = "1";
                    }
                    else
                    {
                        form.Remove(f.Min);
                    }
                }

                forms.Add((from, to, form));
            }

            from = to;
        }

        return forms;
    }

    /// <summary>Whether a recurrent op's state may have this element type (<c>state16.slang</c>): f32, f16 or bf16.</summary>
    private static bool IsRecurrentStateType(DataType type) => type == DataType.F32 || type == DataType.F16 || type == DataType.BF16;

    /// <summary>The <c>STATE_FMT</c> of a recurrent state type (<c>state16.slang</c>): 0 f32, 1 f16, 2 bf16.</summary>
    private static int RecurrentStateFormat(DataType type)
        => type == DataType.F32 ? 0 : type == DataType.F16 ? 1 : type == DataType.BF16 ? 2
            : throw new NotSupportedException($"recurrent state type {type}");

    private void LowerDeltaRule(Node n)
    {
        // q/k may come straight from an absorbed L2Norm: read its input and normalize in the kernel.
        // q/k may repeat the heads of a source in place: read the source's key head h / repeats.
        Node? normQ = _absorbedNorms.GetValueOrDefault(n.Inputs[0]);
        Node? normK = _absorbedNorms.GetValueOrDefault(n.Inputs[1]);
        var groupedQ = _groupedKeyHeads.GetValueOrDefault(n.Inputs[0]);
        var groupedK = _groupedKeyHeads.GetValueOrDefault(n.Inputs[1]);
        bool groupedHeads = groupedQ.Source is not null && groupedK.Source is not null;
        var q = Ref(normQ?.Inputs[0] ?? groupedQ.Source ?? n.Inputs[0]);
        var k = Ref(normK?.Inputs[0] ?? groupedK.Source ?? n.Inputs[1]);
        var v = Ref(n.Inputs[2]);
        var g = Ref(n.Inputs[3]);
        var beta = Ref(n.Inputs[4]);
        var st = Ref(n.Inputs[5]);
        var runs = RecurrentRuns(n, 6);
        var (commits, records, rollback) = RollbackBindings(n);
        var (snaps, snapshot) = SnapshotBindings(n);
        q = EnsureUnitInnerStride(q, 2, "delta-q");
        k = EnsureUnitInnerStride(k, 2, "delta-k");
        v = EnsureUnitInnerStride(v, 2, "delta-v");
        g = EnsureDense(g, "delta-g");
        beta = EnsureDense(beta, "delta-beta");

        var o = Produce(n.Output);
        long HK = q.Shape[1];
        long DK = q.Shape[2];
        long HV = v.Shape[1];
        long DV = v.Shape[2];
        Node[] nodes = [.. new[] { normQ, normK }.OfType<Node>(), n];
        if (groupedHeads && HV != HK * groupedQ.Repeats)
        {
            throw new InvalidOperationException($"GatedDeltaRule: {HV} value heads for {HK} key heads repeated {groupedQ.Repeats} times.");
        }

        // Per-channel decay ([T, HV, DK]), time-invariant gates ([HV]) and the additive rule run token by token only.
        // (From the node's values: dense copies may be flattened.)
        int gRank = n.Inputs[3].Shape.Rank;
        int betaRank = n.Inputs[4].Shape.Rank;
        bool channelDecay = gRank == 3;
        bool additive = n.Attributes.Get("rule", "delta") switch
        {
            "delta" => false,
            "additive" => true,
            var other => throw new NotSupportedException($"GatedDeltaRule: unknown rule '{other}'."),
        };
        bool plainGates = !channelDecay && !additive && gRank == 2 && betaRank == 2;
        // Rollback form: the token-by-token kernel runs first and replays every run's committed rows (and serves the short runs,
        // recording tentative ones); runs long enough for the chunked form, and longer than any tentative run, then take it.
        var chunked = plainGates ? ChunkedDeltaPlan(DK, DV, values: n.Inputs[2]) : null;
        int chunkMin = Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows);
        if (records is not null)
        {
            chunkMin = Math.Max(chunkMin, (int)records.Shape[2] + 1);
        }

        var common = Macros([("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV),
            ("QS0", q.Strides[0]), ("QS1", q.Strides[1]), ("KS0", k.Strides[0]), ("KS1", k.Strides[1]), ("VS0", v.Strides[0]), ("VS1", v.Strides[1]),
            ("SCALE", n.Attributes.Get<float>("scale")),
            ("NORM_Q", normQ is not null), ("EPS_Q", normQ?.Attributes.Get<float>("eps") ?? 0f),
            ("NORM_K", normK is not null), ("EPS_K", normK?.Attributes.Get<float>("eps") ?? 0f),
            ("GROUPED_HEADS", groupedHeads), ("MULTI_SEQ", runs is not null), ("CHANNEL_DECAY", channelDecay), ("ADDITIVE", additive),
            ("G_TS", gRank == 1 ? 0 : HV), ("B_TS", betaRank == 1 ? 0 : HV), ("STATE_FMT", RecurrentStateFormat(st.Type)), .. snapshot]);
        // Output as bf16 at prefill sizes where only the E4M3-writing gated norm reads it (#1229): every form (chunked, token by token,
        // rollback) stores it so, so that the forms keep rounding at the same point.
        long o16Min = DeltaOutputBf16MinRows(n, o);
        if (o16Min > 0)
        {
            common["O16_MIN"] = o16Min.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        // v as bf16 where its conv stored it so (#1248): every kernel of every form loads it so from the same step size.
        long v16Min = DeltaValueBf16MinRows(n, v);
        if (v16Min > 0)
        {
            common["V16_MIN"] = v16Min.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        // The conv producing q and k may have written the chunked form's q / k planes (#1117).
        var qkWritten = ConvWroteQkPlanes(n, q, k, chunked is not null && records is null);
        // Multi-sequence steps without rollback: the chunked form serves the runs of at least chunkMin rows and the token-by-token
        // kernel the shorter ones, each reading and writing only its own runs' state and output rows, so the two run side by side
        // (#2895: the state pass of one ~1K-row prompt fills about half of the SMs, the decode runs' state traffic fills the rest).
        object? sideBySide = chunked is not null && records is null && runs is not null && DiagnosticSwitches.DeltaSideBySide ? new object() : null;
        if (chunked is { } plan && records is null)
        {
            EmitChunkedDeltaRule(nodes, plan, common, chunkMin, q, k, v, g, beta, st, o, runs, snaps, qkWritten: qkWritten, stateGroup: sideBySide);
        }

        int lanesPerRow = Math.Min(DiagnosticSwitches.DeltaLanesPerRow, _opt.SubgroupSize);
        while ((DV * lanesPerRow > 1024 || DK % lanesPerRow != 0) && lanesPerRow > 1)
        {
            lanesPerRow /= 2;
        }

        // Split each head's DV state rows over several workgroups (rows are independent) for occupancy.
        long wantedRowsPerBlock = DiagnosticSwitches.DeltaRowsPerBlock;
        long dvb = DV % wantedRowsPerBlock == 0 ? wantedRowsPerBlock : DV;
        // With the chunked form, the token-by-token kernel serves the short runs (multi-sequence) or the short batches.
        var macros = new Dictionary<string, string>(common, StringComparer.Ordinal);
        foreach (var (key, value) in Macros([("LPR", lanesPerRow), ("DVB", dvb), ("TB", Math.Clamp((channelDecay ? 1536 : 2048) / DK, 1, 16)),
                     ("SEQ_MAX_ROWS", chunked is not null && runs is not null ? chunkMin - 1 : 0), .. rollback]))
        {
            macros[key] = value;
        }

        var kern = Lib("recurrent.slang", "delta_rule", macros);
        Func<Bindings, bool> when = chunked is null || runs is not null ? _ => true : b => Rows(b, q) < chunkMin;
        _disjointGroup = sideBySide;
        Emit($"delta_rule {n.Output.Name}", nodes,
            [new KernelVariant(when, kern, b => new Grid((uint)HV, (uint)(DV / dvb), runs is null ? 1u : (uint)Rows(b, runs)))],
            [Pointer(q), Pointer(k), Pointer(v),
             Pointer(g), Pointer(beta), Pointer(st),
             Pointer(o), .. SeqArgs(runs, commits, records, snaps), TokenArg(q)],
            [q, k, v, g, beta, st, .. SequenceTables(runs, commits, records, snaps)], [o, st, .. records is null ? [] : (TensorRef[])[records]]);
        _disjointGroup = null;
        if (chunked is { } rollbackPlan && records is not null)
        {
            EmitChunkedDeltaRule(nodes, rollbackPlan, common, chunkMin, q, k, v, g, beta, st, o, runs, snaps);
        }
    }
}
