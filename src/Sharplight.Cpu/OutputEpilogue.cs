using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// Elementwise ops fused into a convolution's or matmul's output while its tile is still in cache:
/// y = act(y + columnBias + residual). The column bias is a constant vector over the output's last axis (a MatMul's bias
/// Add), the residual an addend with the output's dense layout; the activation (Relu, Clip, SiLU, ...) gets the
/// parameters <see cref="UnaryOp"/> would get. Saves one to three full passes over the activation per op.
/// </summary>
internal sealed unsafe class OutputEpilogue
{
    /// <summary>Constant f32 vector of <see cref="Columns"/> values added along the output's last axis, or null.</summary>
    public TRef? ColumnBias { get; init; }

    /// <summary>Length of the output's last axis (the period of <see cref="ColumnBias"/>).</summary>
    public long Columns { get; init; } = 1;

    /// <summary>Addend with the output's dims (dense), or null.</summary>
    public TRef? Residual { get; init; }

    /// <summary>Activation applied after the additions, or null.</summary>
    public UnaryKind? Activation { get; init; }

    /// <summary>
    /// Addend applied after the activation, <c>y = act(conv) + shortcut</c> (YOLO C2f bottlenecks, #310), or null: a
    /// channels-last view with <see cref="ChannelsLast.UniformPixels"/> (e.g. a Split half of a concat buffer) read at its own
    /// <see cref="ShortcutPixelStride"/>. Only the channels-last direct and Winograd convs take it, and the channels-last
    /// depthwise conv, which reads it through its own strides (any rank-4 layout, #330; <see cref="ShortcutPixelStride"/> is 0
    /// there); <see cref="Apply"/> and <see cref="ApplyFrom"/> ignore it.
    /// </summary>
    public TRef? Shortcut { get; init; }

    /// <summary>Elements between the pixels of <see cref="Shortcut"/>.</summary>
    public long ShortcutPixelStride { get; init; }

    /// <summary>First activation parameter (Clip: min, LeakyRelu: alpha, ...).</summary>
    public float Scale { get; init; } = 1;

    /// <summary>Second activation parameter (Clip: max, ...).</summary>
    public float Bias { get; init; }

    /// <summary>
    /// Steps applied in order after the activation and before <see cref="Shortcut"/> (#1923), or null: the fake-quantization chains of
    /// a static QDQ CNN (<c>clip(round(y / s), lo, hi)[ · d]</c>) with the residual Adds and activations between them. Ops taking an
    /// epilogue with a tail never get a <see cref="Shortcut"/>.
    /// </summary>
    public EpilogueStage[]? Tail { get; init; }

    /// <summary>True when the epilogue reads an addend at the output's own offsets (<see cref="Residual"/> or an addend of <see cref="Tail"/>).</summary>
    public bool HasResidual => Residual is not null || (Tail is { } tail && Array.Exists(tail, s => s.Addend is not null));

    /// <summary>Tensors the epilogue reads besides the output (for the step's touched list): column bias, residual, shortcut and the tail's operands.</summary>
    public TRef[] Reads
        => [.. new[] { ColumnBias, Residual, Shortcut }.Concat(Tail?.SelectMany(s => new[] { s.Divisor, s.Dequant, s.Addend, s.AddendScale }) ?? []).OfType<TRef>()];

    /// <summary>Profile name suffix, e.g. "+Add+Relu".</summary>
    public string Label => (ColumnBias is null ? "" : "+Bias") + (Residual is null ? "" : "+Add") + (Activation is { } a ? "+" + a : "")
        + (Tail is { } tail ? string.Concat(tail.Select(s => s.Label)) : "") + (Shortcut is null ? "" : "+Add");

    /// <summary>
    /// Applies the epilogue to <paramref name="n"/> outputs at <paramref name="y"/>, element <paramref name="offset"/> of the output
    /// tensor. With a <see cref="ColumnBias"/> the range must not cross the end of an output row.
    /// </summary>
    public void Apply(float* y, long offset, long n)
    {
        if (ColumnBias is { } bias)
        {
            AddInPlace(y, (float*)bias.P + offset % Columns, n);
        }

        if (Residual is { } residual)
        {
            AddInPlace(y, (float*)residual.P + offset, n);
        }

        if (Activation is { } kind)
        {
            ScalarMath.Unary(kind, y, y, n, Scale, Bias);
        }

        ApplyTail(y, offset, n);
    }

    /// <summary>
    /// Applies the epilogue to a block of <paramref name="rows"/> x <paramref name="cols"/> outputs at <paramref name="y"/> (row stride
    /// <paramref name="ld"/>, the output's last axis), element <paramref name="offset"/> of the output tensor: a GEMM's stored tiles in one
    /// call. Same results as <see cref="Apply"/> per row; SiLU (the gate projection of every SwiGLU FFN) runs as one loop over the block
    /// (<see cref="UnaryVectorLoops.SiluRows"/>, #368) instead of a dispatch per tile row.
    /// </summary>
    public void ApplyTile(float* y, long ld, long offset, int rows, int cols)
    {
        if (ColumnBias is not null || Residual is not null || Activation is not UnaryKind.Silu)
        {
            if (Activation is not UnaryKind.Silu)
            {
                for (int i = 0; i < rows; i++)
                {
                    Apply(y + i * ld, offset + i * ld, cols);
                }

                return;
            }

            for (int i = 0; i < rows; i++)
            {
                float* row = y + i * ld;
                long off = offset + i * ld;
                if (ColumnBias is { } bias)
                {
                    AddInPlace(row, (float*)bias.P + off % Columns, cols);
                }

                if (Residual is { } residual)
                {
                    AddInPlace(row, (float*)residual.P + off, cols);
                }
            }
        }

        UnaryVectorLoops.SiluRows(y, ld, rows, cols);
        if (Tail is not null)
        {
            for (int i = 0; i < rows; i++)
            {
                ApplyTail(y + i * ld, offset + i * ld, cols);
            }
        }
    }

    /// <summary>
    /// Writes the epilogue of <paramref name="n"/> raw outputs at <paramref name="src"/> to <paramref name="y"/>, element
    /// <paramref name="offset"/> of the output tensor, in one pass where it can (a copy-out of a GEMM's C block).
    /// </summary>
    public void ApplyFrom(float* src, float* y, long offset, long n)
    {
        float* from = src;
        if (ColumnBias is { } bias)
        {
            Add(from, (float*)bias.P + offset % Columns, y, n);
            from = y;
        }

        if (Residual is { } residual)
        {
            Add(from, (float*)residual.P + offset, y, n);
            from = y;
        }

        if (Activation is { } kind)
        {
            ScalarMath.Unary(kind, from, y, n, Scale, Bias);
        }
        else if (from != y && Tail is { Length: > 0 } tail && tail[0].Divisor is not null)
        {
            // The first fake-quantization reads the raw outputs and writes y (one pass instead of a copy and a pass).
            FakeQuant(from, y, n, tail[0]);
            ApplyTail(y, offset, n, 1);
            return;
        }
        else if (from != y)
        {
            new ReadOnlySpan<float>(from, (int)n).CopyTo(new Span<float>(y, (int)n));
        }

        ApplyTail(y, offset, n);
    }

    /// <summary>
    /// Applies <see cref="Tail"/> (from step <paramref name="first"/>) in place to <paramref name="n"/> outputs at <paramref name="y"/>, element
    /// <paramref name="offset"/> of the output tensor (the offset its addends are read at). Nothing without a tail.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ApplyTail(float* y, long offset, long n, int first = 0)
    {
        if (Tail is not { } tail)
        {
            return;
        }

        for (int k = first; k < tail.Length; k++)
        {
            var stage = tail[k];
            if (stage.Divisor is not null)
            {
                FakeQuant(y, y, n, stage);
            }
            else if (stage.Addend is { } scaled && stage.AddendScale is { } f)
            {
                AddScaled(y, (float*)scaled.P + offset, *(float*)f.P, n);
            }
            else if (stage.Addend is { } addend)
            {
                AddInPlace(y, (float*)addend.P + offset, n);
            }
            else
            {
                ScalarMath.Unary(stage.Activation!.Value, y, y, n, stage.Scale, stage.Bias);
            }
        }
    }

    /// <summary>y[i] = y[i] + fl(a[i] · f): the product rounded on its own (no FMA), as a separate Mul before the Add.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AddScaled(float* y, float* a, float f, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            var vf = Vector512.Create(f);
            for (; i + 16 <= n; i += 16)
            {
                (Vector512.Load(y + i) + Vector512.Load(a + i) * vf).Store(y + i);
            }
        }

        if (CpuIsa.Use256)
        {
            var vf = Vector256.Create(f);
            for (; i + 8 <= n; i += 8)
            {
                (Vector256.Load(y + i) + Vector256.Load(a + i) * vf).Store(y + i);
            }
        }

        for (; i < n; i++)
        {
            float p = a[i] * f;
            y[i] = y[i] + p;
        }
    }

    /// <summary>
    /// d[i] = clip(round(x[i] / s), lo, hi)[ · d] of fake-quantization <paramref name="stage"/>: true division, round half to even, the
    /// clip and the product each rounded as they are — the values of <see cref="FakeQuantOp"/> and of the separate ops. <paramref name="d"/>
    /// may alias <paramref name="x"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FakeQuant(float* x, float* d, long n, EpilogueStage stage)
    {
        float s = *(float*)stage.Divisor!.P;
        bool dequant = stage.Dequant is not null;
        float f = dequant ? *(float*)stage.Dequant!.P : 1f;
        float lo = stage.Lo;
        float hi = stage.Hi;
        long i = 0;
        if (CpuIsa.Use512)
        {
            var vs = Vector512.Create(s);
            var vf = Vector512.Create(f);
            var vlo = Vector512.Create(lo);
            var vhi = Vector512.Create(hi);
            for (; i + 16 <= n; i += 16)
            {
                var q = Vector512.Min(Vector512.Max(Vector512.Round(Vector512.Load(x + i) / vs), vlo), vhi);
                (dequant ? q * vf : q).Store(d + i);
            }
        }

        if (CpuIsa.Use256)
        {
            var vs = Vector256.Create(s);
            var vf = Vector256.Create(f);
            var vlo = Vector256.Create(lo);
            var vhi = Vector256.Create(hi);
            for (; i + 8 <= n; i += 8)
            {
                var q = Vector256.Min(Vector256.Max(Vector256.Round(Vector256.Load(x + i) / vs), vlo), vhi);
                (dequant ? q * vf : q).Store(d + i);
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var vs = Vector128.Create(s);
            var vf = Vector128.Create(f);
            var vlo = Vector128.Create(lo);
            var vhi = Vector128.Create(hi);
            for (; i + 4 <= n; i += 4)
            {
                var q = Vector128.Min(Vector128.Max(Vector128.Round(Vector128.Load(x + i) / vs), vlo), vhi);
                (dequant ? q * vf : q).Store(d + i);
            }
        }

        for (; i < n; i++)
        {
            float q = Math.Min(Math.Max(MathF.Round(x[i] / s, MidpointRounding.ToEven), lo), hi);
            d[i] = dequant ? q * f : q;
        }
    }

    /// <summary>Applies the epilogue to whole output rows [<paramref name="row0"/>, <paramref name="row1"/>) of a dense [rows, <see cref="Columns"/>] output.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ApplyRows(float* y, long row0, long row1)
    {
        for (long r = row0; r < row1; r++)
        {
            Apply(y + r * Columns, r * Columns, Columns);
        }
    }

    private static void AddInPlace(float* y, float* r, long n) => Add(y, r, y, n);

    /// <summary>Adds <see cref="Shortcut"/>'s channels [<paramref name="c0"/>, + <paramref name="n"/>) of pixel <paramref name="pixel"/> to <paramref name="y"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AddShortcut(float* y, long pixel, long c0, long n) => Add(y, (float*)Shortcut!.P + pixel * ShortcutPixelStride + c0, y, n);

    /// <summary>d[i] = a[i] + b[i]; <paramref name="d"/> may alias <paramref name="a"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Add(float* a, float* b, float* d, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                (Vector512.Load(a + i) + Vector512.Load(b + i)).Store(d + i);
            }
        }

        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                (Vector256.Load(a + i) + Vector256.Load(b + i)).Store(d + i);
            }
        }

        for (; i < n; i++)
        {
            d[i] = a[i] + b[i];
        }
    }
}
