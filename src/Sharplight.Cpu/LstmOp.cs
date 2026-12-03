using System.Numerics;
using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The recurrence of one LSTM direction over a dense f32 time-major signal (see <c>StandardOps.Lstm</c>); sequential over time. With spans
/// (i32 [S, 2], first row and row count) every sequence runs its own recurrence, the sequences in parallel.
/// </summary>
internal sealed unsafe class LstmOp : CpuOp
{
    private readonly TRef _gates;
    private readonly TRef _w;
    private readonly TRef _y;
    private readonly TRef? _spans;
    private readonly bool _reverse;
    private readonly Action<int> _body;
    private long _steps;

    /// <summary>Creates the op.</summary>
    public LstmOp(TRef gates, TRef w, TRef y, bool reverse, TRef? spans = null)
    {
        _gates = gates;
        _w = w;
        _y = y;
        _reverse = reverse;
        _spans = spans;
        _body = Span;
    }

    public override string Name => "Lstm";

    public override void Run(RunParameters p)
    {
        _steps = _gates.Dim(0, p);
        if (_spans is null)
        {
            Recur(0, _steps);
            return;
        }

        CpuParallel.For((int)_spans.Dim(0, p), _body);
    }

    private void Span(int s)
    {
        int* spans = (int*)_spans!.P;
        long first = Math.Clamp(spans[s * 2], 0, _steps);
        long count = Math.Clamp(spans[(s * 2) + 1], 0, _steps - first);
        Recur(first, count);
    }

    // The recurrence over rows [first, first + steps) from a zero state.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Recur(long first, long steps)
    {
        int h = (int)_w.Dims[1];
        float* gates = (float*)_gates.P;
        float* w = (float*)_w.P;
        float* y = (float*)_y.P;
        var c = new float[h];
        var prev = new float[h];
        var z = new float[4 * h];
        for (long s = 0; s < steps; s++)
        {
            long t = first + (_reverse ? steps - 1 - s : s);
            float* g = gates + (t * 4 * h);
            for (int r = 0; r < 4 * h; r++)
            {
                z[r] = g[r] + Dot(w + ((long)r * h), prev, h);
            }

            float* o = y + (t * h);
            for (int j = 0; j < h; j++)
            {
                float i = Sigmoid(z[j]);
                float f = Sigmoid(z[h + j]);
                float gg = VectorActivations.Tanh(z[(2 * h) + j]);
                float oo = Sigmoid(z[(3 * h) + j]);
                c[j] = (f * c[j]) + (i * gg);
                o[j] = oo * VectorActivations.Tanh(c[j]);
            }

            new ReadOnlySpan<float>(o, h).CopyTo(prev);
        }
    }

    private static float Sigmoid(float v) => 1f / (1f + VectorExp.Exp(-v));

    private static float Dot(float* a, float[] b, int n)
    {
        var acc = Vector<float>.Zero;
        int i = 0;
        int width = Vector<float>.Count;
        fixed (float* pb = b)
        {
            for (; i + width <= n; i += width)
            {
                acc += Vector.Load(a + i) * Vector.Load(pb + i);
            }

            float sum = Vector.Sum(acc);
            for (; i < n; i++)
            {
                sum += a[i] * pb[i];
            }

            return sum;
        }
    }
}
