using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Support check of the Mamba-2 scan: f32 inputs and an f32, f16 or bf16 state (anything else is partitioned to the CPU provider).
    /// </summary>
    private static OpSupport SupportsSelectiveScan(Node node)
    {
        foreach (var v in node.Inputs.Take(7))
        {
            if (v.Type != DataType.F32)
            {
                return OpSupport.No($"SelectiveScan needs f32 inputs, got {v.Type} for {v.Name}");
            }
        }

        return IsRecurrentStateType(node.Inputs[7].Type)
            ? OpSupport.Yes
            : OpSupport.No($"SelectiveScan state must be f32, f16 or bf16, got {node.Inputs[7].Type}");
    }

    /// <summary>Mamba-2 selective scan: one workgroup per (head, block of state rows); the state is updated in place.</summary>
    private void LowerSelectiveScan(Node n)
    {
        var x = Ref(n.Inputs[0]);
        var dt = Ref(n.Inputs[1]);
        var dtb = Ref(n.Inputs[2]);
        var a = Ref(n.Inputs[3]);
        var b = Ref(n.Inputs[4]);
        var c = Ref(n.Inputs[5]);
        var d = Ref(n.Inputs[6]);
        var st = Ref(n.Inputs[7]);
        var runs = RecurrentRuns(n, 8);
        var (commits, records, rollback) = RollbackBindings(n);
        var (snaps, snapshot) = SnapshotBindings(n);
        x = EnsureUnitInnerStride(x, 2, "ssm-x");
        dt = EnsureUnitInnerStride(dt, 1, "ssm-dt");
        b = EnsureUnitInnerStride(b, 2, "ssm-B");
        c = EnsureUnitInnerStride(c, 2, "ssm-C");
        dtb = EnsureDense(dtb, "ssm-dtb");
        a = EnsureDense(a, "ssm-A");
        d = EnsureDense(d, "ssm-D");

        var y = Produce(n.Output);
        long H = x.Shape[1];
        long P = x.Shape[2];
        long G = b.Shape[1];
        long N = b.Shape[2];
        // Rows of a head are independent: PB rows per workgroup, each owned by LPR lanes (lanes of a row stay inside one subgroup).
        int lanesPerRow = _opt.Has(DeviceFeatures.SubgroupOps) ? Math.Min(DiagnosticSwitches.SsmLanesPerRow, _opt.SubgroupSize) : 1;
        while (N % lanesPerRow != 0 && lanesPerRow > 1)
        {
            lanesPerRow /= 2;
        }

        long rowsPerBlock = 16;
        while (rowsPerBlock > 1 && (P % rowsPerBlock != 0 || rowsPerBlock * lanesPerRow > 256))
        {
            rowsPerBlock /= 2;
        }

        // Chunked SSD form (chunked.slang, SSD) for long runs: a scalar decay per head and head sizes the chunk kernels take; in the
        // rollback form after the token-by-token kernel (which replays the committed rows), for runs longer than any tentative one.
        bool scalarDecay = a.Rank == 1;
        var chunked = scalarDecay && DiagnosticSwitches.SsmChunked ? ChunkedDeltaPlan(N, P, ssd: true) : null;
        int chunkMin = Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows);
        if (records is not null)
        {
            chunkMin = Math.Max(chunkMin, (int)records.Shape[2] + 1);
        }

        void EmitChunked(DeltaChunkPlan plan)
        {
            var common = Macros([("HK", G), ("HV", H), ("DK", N), ("DV", P),
                ("QS0", c.Strides[0]), ("QS1", c.Strides[1]), ("KS0", b.Strides[0]), ("KS1", b.Strides[1]), ("VS0", x.Strides[0]), ("VS1", x.Strides[1]),
                ("SCALE", 1f), ("GROUPED_HEADS", true), ("MULTI_SEQ", runs is not null), ("SSD", true), ("DT_MIN", n.Attributes.Get("dt_min", 0f)),
                ("G_TS", dt.Strides[0]), ("G_HS", 1), ("STATE_FMT", RecurrentStateFormat(st.Type)), .. snapshot]);
            EmitChunkedDeltaRule([n], plan, common, chunkMin, c, b, x, dt, dtb, st, y, runs, snaps, ssd: (a, d));
        }

        if (chunked is { } plan && records is null)
        {
            EmitChunked(plan);
        }

        long timeBlock = Math.Clamp(2048 / N, 1, 16);
        var k = Lib("ssm.slang", "ssm_scan", Macros([("H", H), ("P", P), ("G", G), ("N", N),
            ("XS0", x.Strides[0]), ("XS1", x.Strides[1]), ("DTS0", dt.Strides[0]), ("BS0", b.Strides[0]), ("BS1", b.Strides[1]), ("CS0", c.Strides[0]), ("CS1", c.Strides[1]),
            ("LPR", lanesPerRow), ("PB", rowsPerBlock), ("TB", timeBlock), ("DT_MIN", n.Attributes.Get("dt_min", 0f)), ("MULTI_SEQ", runs is not null), ("A_STATE", a.Rank == 2),
            ("STATE_FMT", RecurrentStateFormat(st.Type)), ("SEQ_MAX_ROWS", chunked is not null && runs is not null ? chunkMin - 1 : 0), .. rollback, .. snapshot]));
        Func<Bindings, bool> when = chunked is null || runs is not null ? _ => true : bd => Rows(bd, x) < chunkMin;
        Emit($"ssm_scan {n.Output.Name}", [n],
            [new KernelVariant(when, k, b => new Grid((uint)H, (uint)(P / rowsPerBlock), runs is null ? 1u : (uint)Rows(b, runs)))],
            [Pointer(x), Pointer(dt), Pointer(dtb), Pointer(a),
             Pointer(b), Pointer(c), Pointer(d), Pointer(st),
             Pointer(y), .. SeqArgs(runs, commits, records, snaps), TokenArg(x)],
            [x, dt, dtb, a, b, c, d, st, .. SequenceTables(runs, commits, records, snaps)], [y, st, .. records is null ? [] : (TensorRef[])[records]]);
        if (chunked is { } rollbackPlan && records is not null)
        {
            EmitChunked(rollbackPlan);
        }
    }
}
