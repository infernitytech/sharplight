using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The largest and / or smallest value of a whole dense f32 tensor (<c>Reduce</c> max / min over every axis, #1714), in parallel over
/// ranges of the tensor and in one pass for both: DynamicQuantizeLinear reduces its input both ways. <see cref="ReduceOp"/> runs a
/// reduction to one value on one thread. Max and min do not depend on the order, so the values equal <see cref="ReduceOp"/>'s.
/// </summary>
internal sealed unsafe class MinMaxOp : CpuOp
{
    /// <summary>Elements per range below which a range is not split further.</summary>
    private const long MinChunk = 32 * 1024;

    private const int MaxChunks = 256;

    private readonly TRef _x;
    private readonly TRef? _max;
    private readonly TRef? _min;
    private readonly float* _partials;
    private readonly Action<int> _body;
    private long _n;
    private long _per;

    /// <param name="x">The dense f32 tensor.</param>
    /// <param name="max">One-element output of the largest value, or null.</param>
    /// <param name="min">One-element output of the smallest value, or null.</param>
    public MinMaxOp(TRef x, TRef? max, TRef? min)
    {
        _x = x;
        _max = max;
        _min = min;
        _partials = (float*)Mem.Alloc(2L * MaxChunks * sizeof(float), false);
        _body = Body;
    }

    /// <inheritdoc/>
    public override string Name => "Reduce." + (_max is not null && _min is not null ? "MinMax" : _max is not null ? "Max" : "Min");

    /// <inheritdoc/>
    public override void Dispose() => Mem.Free((byte*)_partials);

    /// <inheritdoc/>
    public override void Run(RunParameters p)
    {
        _n = _x.Elements(p);
        int chunks = (int)Math.Min(MaxChunks, CpuParallel.Chunks(_n, MinChunk));
        _per = (_n + chunks - 1) / chunks;
        chunks = (int)Math.Max(1, (_n + _per - 1) / _per);
        CpuParallel.For(chunks, _body);
        float max = float.NegativeInfinity;
        float min = float.PositiveInfinity;
        for (int c = 0; c < chunks; c++)
        {
            max = Math.Max(max, _partials[2 * c]);
            min = Math.Min(min, _partials[2 * c + 1]);
        }

        if (_max is not null)
        {
            *(float*)_max.P = max;
        }

        if (_min is not null)
        {
            *(float*)_min.P = min;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int chunk)
    {
        long s = chunk * _per;
        long e = Math.Min(_n, s + _per);
        float* x = (float*)_x.P;
        float max = float.NegativeInfinity;
        float min = float.PositiveInfinity;
        long i = s;
        if (CpuIsa.Use256 && e - s >= 32)
        {
            var hi0 = Vector256.Create(float.NegativeInfinity);
            var hi1 = hi0;
            var lo0 = Vector256.Create(float.PositiveInfinity);
            var lo1 = lo0;
            for (; i + 16 <= e; i += 16)
            {
                var a = Vector256.Load(x + i);
                var b = Vector256.Load(x + i + 8);
                hi0 = Vector256.Max(hi0, a);
                lo0 = Vector256.Min(lo0, a);
                hi1 = Vector256.Max(hi1, b);
                lo1 = Vector256.Min(lo1, b);
            }

            var hi = Vector256.Max(hi0, hi1);
            var lo = Vector256.Min(lo0, lo1);
            for (int l = 0; l < 8; l++)
            {
                max = Math.Max(max, hi.GetElement(l));
                min = Math.Min(min, lo.GetElement(l));
            }
        }
        else if (Vector128.IsHardwareAccelerated && e - s >= 8)
        {
            var hi = Vector128.Create(float.NegativeInfinity);
            var lo = Vector128.Create(float.PositiveInfinity);
            for (; i + 4 <= e; i += 4)
            {
                var a = Vector128.Load(x + i);
                hi = Vector128.Max(hi, a);
                lo = Vector128.Min(lo, a);
            }

            for (int l = 0; l < 4; l++)
            {
                max = Math.Max(max, hi.GetElement(l));
                min = Math.Min(min, lo.GetElement(l));
            }
        }

        for (; i < e; i++)
        {
            max = Math.Max(max, x[i]);
            min = Math.Min(min, x[i]);
        }

        _partials[2 * chunk] = max;
        _partials[2 * chunk + 1] = min;
    }
}
