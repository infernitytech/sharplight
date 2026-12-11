using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// Causal depthwise conv with carried state (+ optional SiLU). Rollback form: a record row is the input row x [C]; replay shifts
/// recorded rows into the window. A 16-bit state (bf16 / f16, #2313) is widened into an f32 copy for the step and narrowed back after it;
/// every input is rounded to the state type where it is read, so a tap has the same value from x or from the window (as recurrent.slang's
/// <c>x_load</c>).
/// </summary>
internal sealed unsafe class CausalConv1dOp : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _w;
    private readonly TRef _state;
    private readonly TRef _y;
    private readonly TRef? _bias;
    private readonly bool _silu;
    private readonly bool _staticWeight;
    private readonly long _c;
    private readonly long _k;
    private readonly float* _wT; // [K, C]
    private readonly Action<int> _body;
    private bool _transposed;
    private long _t;
    private long _per;
    private readonly TRef? _runs;   // multi-sequence: [U, 4] (slot, firstRow, count, firstPos); state [S, K-1, C]
    private readonly long _slotStride;
    private long _u;
    private readonly RollbackTables? _rollback;
    private readonly StateSnapshotTable? _snapshots;
    private readonly bool _state16;
    private readonly bool _bf16;
    private readonly long _slots;
    private readonly float* _wide;   // 16-bit state: the f32 copy of every slot during a step
    public override string Name => "CausalConv1d";

    public CausalConv1dOp(TRef x, TRef w, TRef state, TRef y, bool silu, bool staticWeight, TRef? bias = null, TRef? runs = null, RollbackTables? rollback = null,
        StateSnapshotTable? snapshots = null)
    {
        _snapshots = snapshots;
        _rollback = rollback;
        _bias = bias;
        _x = x;
        _w = w;
        _state = state;
        _y = y;
        _silu = silu;
        _staticWeight = staticWeight;
        _runs = runs;
        _c = w.Dims[0];
        _k = w.Dims[1];
        int o = runs is null ? 0 : 1;
        if (x.Dims[1] != _c || state.Dims[o] != _k - 1 || state.Dims[o + 1] != _c)
        {
            throw new ArgumentException("CausalConv1d shape mismatch.");
        }

        _slotStride = (_k - 1) * _c;
        _state16 = RecurrentState16.ElementBytes(state.Type, Name) == 2;
        _bf16 = state.Type == DataType.BF16;
        _slots = runs is null ? 1 : state.Dims[0];
        _wide = _state16 ? (float*)Mem.Alloc(Math.Max(1, _slots * _slotStride) * 4, false) : null;
        _wT = (float*)Mem.Alloc(_c * _k * 4, false);
        _body = Body;
    }

    public override void Dispose()
    {
        Mem.Free((byte*)_wT);
        if (_wide is not null)
        {
            Mem.Free((byte*)_wide);
        }
    }

    /// <summary>The f32 state the step works on: the state itself, or the widened copy of a 16-bit one.</summary>
    private float* StateF => _state16 ? _wide : (float*)_state.P;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Transpose()
    {
        float* w = (float*)_w.P;
        for (long c = 0; c < _c; c++)
        {
            for (long j = 0; j < _k; j++)
            {
                _wT[j * _c + c] = w[c * _w.Strides[0] + j * _w.Strides[1]];
            }
        }
    }

    /// <summary>Run u: (state slot, first row, row count).</summary>
    private (long Slot, long Row, long Count) RunAt(long u)
    {
        if (_runs is null)
        {
            return (0, 0, _t);
        }

        int* r = (int*)_runs.P + u * 4;
        return (r[0], r[1], r[2]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        if (!_staticWeight || !_transposed)
        {
            Transpose();
            _transposed = true;
        }
        _t = _x.Dim(0, p);
        if (_t == 0)
        {
            return;
        }

        _u = _runs is null ? 1 : _runs.Dim(0, p);
        long slots = _slots;
        if (_state16)
        {
            RecurrentState16.Widen((ushort*)_state.P, _wide, slots * _slotStride, _bf16);
        }

        for (long u = 0; u < _u; u++)
        {
            var (sl, r0, cnt) = RunAt(u);
            if ((ulong)sl >= (ulong)slots || r0 < 0 || cnt < 0 || r0 + cnt > _t)
            {
                throw new InvalidOperationException($"CausalConv1d: bad sequence run {u}.");
            }

            if (_runs is not null && ((int*)_runs.P)[u * 4 + 3] == 0)
            {
                new Span<float>(StateF + sl * _slotStride, (int)_slotStride).Clear();
            }

            if (_rollback is not null)
            {
                var plan = _rollback.Plan(u, sl, cnt, ((int*)_runs!.P)[u * 4 + 3]);
                for (int i = 0; i < plan.Replay; i++)
                {
                    PushRow(StateF + sl * _slotStride, plan.ReadRecords + i * _rollback.Width);
                }
            }
        }

        if (_state16 && _rollback is not null)
        {
            // Replayed record rows are the raw inputs: round them as the window holds them.
            RecurrentState16.Round(_wide, slots * _slotStride, _bf16);
        }

        int chunks = (int)Math.Max(1, Math.Min(CpuParallel.Threads * 2L, _c / 256));
        _per = ((_c + chunks - 1) / chunks + 7) & ~7L;
        CpuParallel.For(chunks, _body);
        for (long u = 0; u < _u; u++)
        {
            var (sl, r0, cnt) = RunAt(u);
            var plan = _rollback?.Plan(u, sl, cnt, ((int*)_runs!.P)[u * 4 + 3]) ?? default;
            if (!plan.Tentative)
            {
                float* st = StateF + sl * _slotStride;
                var snaps = _snapshots?.At(u, cnt, _state.Dims[0], Name) ?? default;
                if (snaps.K1 > 0)
                {
                    // The windows after the run's first k rows, from the state the run started with.
                    StoreSnapshot(st, snaps.Row1, r0, snaps.K1);
                }

                if (snaps.K2 > 0)
                {
                    StoreSnapshot(st, snaps.Row2, r0, snaps.K2);
                }

                UpdateState(st, r0, cnt);
                continue;
            }

            // A tentative run leaves the window at its start and records its input rows for a later replay.
            for (long i = 0; i < cnt; i++)
            {
                Buffer.MemoryCopy(_x.F(r0 + i), plan.WriteRecords + i * _rollback!.Width, _c * 4, _c * 4);
            }
        }

        if (_state16)
        {
            // The windows took raw input rows: round them to the state type, then store (exact).
            RecurrentState16.Round(_wide, slots * _slotStride, _bf16);
            RecurrentState16.Narrow(_wide, (ushort*)_state.P, slots * _slotStride, _bf16);
        }
    }

    /// <summary>Shifts the window by one row and appends <paramref name="row"/> [C].</summary>
    private void PushRow(float* st, float* row)
    {
        long km1 = _k - 1;
        if (km1 == 0)
        {
            return;
        }

        Buffer.MemoryCopy(st + _c, st, (km1 - 1) * _c * 4, (km1 - 1) * _c * 4);
        Buffer.MemoryCopy(row, st + (km1 - 1) * _c, _c * 4, _c * 4);
    }

    /// <summary>The window after the first <paramref name="k"/> rows of the run at row <paramref name="r0"/> (slot window <paramref name="st"/> at its start) into state row <paramref name="row"/>.</summary>
    private void StoreSnapshot(float* st, long row, long r0, long k)
    {
        float* snapshot = StateF + row * _slotStride;
        Buffer.MemoryCopy(st, snapshot, _slotStride * 4, _slotStride * 4);
        UpdateState(snapshot, r0, k);
    }

    /// <summary>state := last K-1 rows of [state; x[r0 .. r0+t)].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void UpdateState(float* st, long r0, long t)
    {
        long km1 = _k - 1;
        if (km1 == 0 || t == 0)
        {
            return;
        }

        if (t >= km1)
        {
            for (long i = 0; i < km1; i++)
            {
                Buffer.MemoryCopy(_x.F(r0 + t - km1 + i), st + i * _c, _c * 4, _c * 4);
            }
        }
        else
        {
            Buffer.MemoryCopy(st + t * _c, st, (km1 - t) * _c * 4, (km1 - t) * _c * 4);
            for (long i = 0; i < t; i++)
            {
                Buffer.MemoryCopy(_x.F(r0 + i), st + (km1 - t + i) * _c, _c * 4, _c * 4);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int ch)
    {
        long c0 = ch * _per;
        long c1 = Math.Min(_c, c0 + _per);
        if (c0 >= c1)
        {
            return;
        }

        long km1 = _k - 1;
        // 16-bit state: input rows rounded to the state type over this chunk's channels (indexed from channel 0, as x's rows).
        float* rounded = _state16 ? (float*)Mem.Alloc((c1 - c0) * 4, false) - c0 : null;
        try
        {
            BodyRuns(c0, c1, km1, rounded);
        }
        finally
        {
            if (rounded is not null)
            {
                Mem.Free((byte*)(rounded + c0));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void BodyRuns(long c0, long c1, long km1, float* rounded)
    {
        for (long u = 0; u < _u; u++)
        {
        var (sl, r0, cnt) = RunAt(u);
        float* st = StateF + sl * _slotStride;
        for (long t = 0; t < cnt; t++)
        {
            float* y = (float*)_y.P + (r0 + t) * _c;
            for (long j = 0; j < _k; j++)
            {
                long wr = t + j;
                float* src = wr < km1 ? st + wr * _c : _x.F(r0 + wr - km1);
                if (rounded is not null && wr >= km1)
                {
                    for (long i0 = c0; i0 < c1; i0++)
                    {
                        rounded[i0] = _bf16 ? BFloat16.Round(src[i0]) : Simd.HalfToFloat(Simd.FloatToHalf(src[i0]));
                    }

                    src = rounded;
                }

                float* w = _wT + j * _c;
                long i = c0;
                if (j == 0)
                {
                    if (CpuIsa.Use256)
                        {
                            for (; i + 8 <= c1; i += 8)
                            {
                                (Vector256.Load(src + i) * Vector256.Load(w + i)).Store(y + i);
                            }
                        }

                        for (; i < c1; i++)
                        {
                            y[i] = src[i] * w[i];
                        }
                    }
                else
                {
                    if (CpuIsa.Use256)
                        {
                            for (; i + 8 <= c1; i += 8)
                            {
                                Vector256.FusedMultiplyAdd(Vector256.Load(src + i), Vector256.Load(w + i), Vector256.Load(y + i)).Store(y + i);
                            }
                        }

                        for (; i < c1; i++)
                        {
                            y[i] += src[i] * w[i];
                        }
                    }
            }
            if (_bias is not null) { float* bi = (float*)_bias.P; for (long i = c0; i < c1; i++)
                    {
                        y[i] += bi[i];
                    }
                }
            if (_silu)
                {
                    ScalarMath.Unary(UnaryKind.Silu, y + c0, y + c0, c1 - c0, 1, 0);
                }
            }
        }
    }
}
