using System.Numerics;
using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// DFT along the second-to-last axis of a dense f32 <c>[..., N, C]</c> (see <c>StandardOps.Dft</c>), one FFT per row in double precision.
/// </summary>
internal sealed unsafe class DftOp(TRef x, TRef y, int length, int outBins, bool inverse, bool realOutput) : CpuOp
{
    private readonly FftPlan _plan = new(length);
    private readonly int _inLength = (int)x.Dims[^2];
    private readonly int _inComponents = (int)x.Dims[^1];

    public override string Name => "Dft";

    /// <summary>Rows per parallel task (one FFT each).</summary>
    private const int RowsPerTask = 16;

    [ThreadStatic]
    private static Complex[]? t_buffer;

    [ThreadStatic]
    private static Complex[]? t_scratch;

    private long _rows;
    private Action<int>? _body;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        _rows = x.Elements(p) / (_inLength * _inComponents);
        _body ??= Body;
        CpuParallel.For((int)((_rows + RowsPerTask - 1) / RowsPerTask), _body);
    }

    // Rows [task · RowsPerTask, ...): the work buffers are per thread, the plan is read-only.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int task)
    {
        var buffer = t_buffer is { } b && b.Length >= length ? b : t_buffer = new Complex[length];
        var scratch = t_scratch is { } s && s.Length >= _plan.ScratchLength ? s : t_scratch = new Complex[_plan.ScratchLength];
        var row = buffer.AsSpan(0, length);
        var work = scratch.AsSpan(0, _plan.ScratchLength);
        float* input = (float*)x.P;
        float* output = (float*)y.P;
        int outComponents = realOutput ? 1 : 2;
        double scale = inverse ? 1.0 / length : 1.0;
        long end = Math.Min(_rows, (long)(task + 1) * RowsPerTask);
        for (long r = (long)task * RowsPerTask; r < end; r++)
        {
            Load(input + (r * _inLength * _inComponents), row);
            _plan.Transform(row, inverse, work);
            float* o = output + (r * outBins * outComponents);
            for (int k = 0; k < outBins; k++)
            {
                o[k * outComponents] = (float)(row[k].Real * scale);
                if (!realOutput)
                {
                    o[(k * 2) + 1] = (float)(row[k].Imaginary * scale);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Load(float* row, Span<Complex> buffer)
    {
        buffer.Clear();
        int used = Math.Min(_inLength, realOutput ? (length / 2) + 1 : length);
        for (int n = 0; n < used; n++)
        {
            double re = row[n * _inComponents];
            double im = _inComponents == 2 ? row[(n * 2) + 1] : 0;
            buffer[n] = new Complex(re, im);
        }

        if (!realOutput)
        {
            return;
        }

        // numpy irfft: the imaginary parts of the DC and Nyquist bins are ignored; bin k mirrors to L - k as its conjugate.
        buffer[0] = new Complex(buffer[0].Real, 0);
        if (length % 2 == 0 && length / 2 < used)
        {
            buffer[length / 2] = new Complex(buffer[length / 2].Real, 0);
        }

        for (int k = 1; k < used; k++)
        {
            if (length - k > k)
            {
                buffer[length - k] = Complex.Conjugate(buffer[k]);
            }
        }
    }
}
