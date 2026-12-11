using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Modal (diagonal complex) recurrence (see <c>StandardOps.ModalScan</c>; StripedHyena's long convolution): per channel sequential over tokens,
/// the channels are independent, so channel chunks run in parallel. Rollback form: a record row is x (C floats); a tentative run advances a
/// task-local copy of its state rows. The state is f32 (complex pairs).
/// </summary>
internal sealed unsafe class ModalScanOp : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _poles;
    private readonly TRef _residues;
    private readonly TRef _state;
    private readonly TRef _y;
    private readonly TRef? _runs;   // multi-sequence: [U, 4] (slot, firstRow, count, firstPos); state [S, C, N, 2]
    private readonly RollbackTables? _rollback;
    private readonly StateSnapshotTable? _snapshots;
    private readonly int _c;
    private readonly int _n;
    private readonly Action<int> _body;
    private long _t;
    private long _u;
    private int _chunks;
    private int _per;
    private float* _scratch;        // tentative runs: per task, an f32 copy of its state rows
    private long _scratchFloats;

    public override string Name => "ModalScan";

    public ModalScanOp(TRef x, TRef poles, TRef residues, TRef state, TRef y, TRef? runs = null, RollbackTables? rollback = null,
        StateSnapshotTable? snapshots = null)
    {
        _x = x;
        _poles = poles;
        _residues = residues;
        _state = state;
        _y = y;
        _runs = runs;
        _rollback = rollback;
        _snapshots = snapshots;
        _c = (int)x.Dims[1];
        _n = (int)poles.Dims[1];
        int o = runs is null ? 0 : 1;
        if (poles.Dims[0] != _c || poles.Dims[2] != 2 || residues.Dims[0] != _c || residues.Dims[1] != _n || residues.Dims[2] != 2)
        {
            throw new ArgumentException("ModalScan: poles / residues must be [C, N, 2].");
        }

        if (state.Dims[o] != _c || state.Dims[o + 1] != _n || state.Dims[o + 2] != 2)
        {
            throw new ArgumentException("ModalScan: state shape mismatch.");
        }

        _body = Body;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        _t = _x.Dim(0, p);
        if (_t == 0)
        {
            return;
        }

        long slotFloats = (long)_c * _n * 2;
        _u = _runs is null ? 1 : _runs.Dim(0, p);
        if (_runs is not null)
        {
            for (long u = 0; u < _u; u++)
            {
                int* r = (int*)_runs.P + u * 4;
                if ((uint)r[0] >= _state.Dims[0] || r[1] < 0 || r[2] < 0 || r[1] + r[2] > _t)
                {
                    throw new InvalidOperationException($"ModalScan: bad sequence run {u}.");
                }

                if (r[3] == 0)
                {
                    new Span<float>((float*)_state.P + r[0] * slotFloats, checked((int)slotFloats)).Clear();
                }
            }
        }

        // Chunks of at least 64 channels, about two per thread.
        _chunks = Math.Max(1, Math.Min((_c + 63) / 64, CpuParallel.Threads * 2));
        _per = (_c + _chunks - 1) / _chunks;
        if (_rollback is not null && _scratchFloats < slotFloats)
        {
            Mem.Free((byte*)_scratch);
            _scratchFloats = slotFloats;
            _scratch = (float*)Mem.Alloc(_scratchFloats * sizeof(float), false);
        }

        CpuParallel.For(_chunks, _body);
    }

    public override void Dispose() => Mem.Free((byte*)_scratch);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int task)
    {
        int c0 = task * _per;
        int c1 = Math.Min(_c, c0 + _per);
        if (c0 >= c1)
        {
            return;
        }

        long rowFloats = (long)_n * 2;
        long chunkFloats = (c1 - c0) * rowFloats;
        for (long u = 0; u < _u; u++)
        {
            long slot = 0;
            long t0 = 0;
            long t1 = _t;
            long position = 0;
            if (_runs is not null)
            {
                int* r = (int*)_runs.P + u * 4;
                slot = r[0];
                t0 = r[1];
                t1 = t0 + r[2];
                position = r[3];
            }

            // S is indexed like the slot's state: S + c · 2N.
            float* S = (float*)_state.P + slot * _c * rowFloats;
            var plan = _rollback?.Plan(u, slot, t1 - t0, position) ?? default;
            for (int i = 0; i < plan.Replay; i++)
            {
                Advance(S, plan.ReadRecords + i * _rollback!.Width, null, c0, c1);
            }

            if (plan.Tentative)
            {
                // The slot's state stays at the run's start (after the replay): advance a copy of this task's channels.
                float* copy = _scratch + c0 * rowFloats;
                Buffer.MemoryCopy(S + c0 * rowFloats, copy, chunkFloats * 4, chunkFloats * 4);
                S = _scratch;
                for (long t = t0; t < t1; t++)
                {
                    float* x = (float*)_x.P + t * _x.Strides[0];
                    float* rec = plan.WriteRecords + (t - t0) * _rollback!.Width;
                    Buffer.MemoryCopy(x + c0, rec + c0, (c1 - c0) * 4L, (c1 - c0) * 4L);
                }
            }

            var snaps = plan.Tentative || _snapshots is null ? default : _snapshots.At(u, t1 - t0, _state.Dims[0], Name);
            for (long t = t0; t < t1; t++)
            {
                if (snaps.RowAfter(t - t0) is var snapshotRow and >= 0)
                {
                    StoreSnapshot(S, snapshotRow, c0, c1);
                }

                Advance(S, (float*)_x.P + t * _x.Strides[0], (float*)_y.P + t * _c, c0, c1);
            }

            if (snaps.RowAfter(t1 - t0) is var lastRow and >= 0)
            {
                StoreSnapshot(S, lastRow, c0, c1);
            }
        }
    }

    private void StoreSnapshot(float* S, long row, int c0, int c1)
    {
        long rowFloats = (long)_n * 2;
        long floats = (c1 - c0) * rowFloats;
        Buffer.MemoryCopy(S + c0 * rowFloats, (float*)_state.P + (row * _c + c0) * rowFloats, floats * 4, floats * 4);
    }

    /// <summary>Advances channels [c0, c1) of <paramref name="S"/> by one token <paramref name="x"/> [C]; writes y unless it is null (replay).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Advance(float* S, float* x, float* y, int c0, int c1)
    {
        int n = _n;
        float* poles = (float*)_poles.P;
        float* residues = (float*)_residues.P;
        for (int c = c0; c < c1; c++)
        {
            float xc = x[c];
            float* s = S + (long)c * n * 2;
            float* p = poles + (long)c * n * 2;
            float* r = residues + (long)c * n * 2;
            float sum = 0;
            for (int i = 0; i < 2 * n; i += 2)
            {
                float re = MathF.FusedMultiplyAdd(p[i], s[i], MathF.FusedMultiplyAdd(-p[i + 1], s[i + 1], xc));
                float im = MathF.FusedMultiplyAdd(p[i], s[i + 1], p[i + 1] * s[i]);
                s[i] = re;
                s[i + 1] = im;
                sum = MathF.FusedMultiplyAdd(r[i], re, MathF.FusedMultiplyAdd(-r[i + 1], im, sum));
            }

            if (y != null)
            {
                y[c] = sum;
            }
        }
    }
}
