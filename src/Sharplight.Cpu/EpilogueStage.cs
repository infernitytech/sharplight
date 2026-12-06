namespace Sharplight.Cpu;

/// <summary>
/// One step of an <see cref="OutputEpilogue.Tail"/> (#1923), exactly one of: a fake-quantization <c>clip(round(y / s), lo, hi)</c>
/// (optionally times d; the arithmetic of <see cref="FakeQuantOp"/>), an addend with the output's layout, or an activation with the
/// parameters <see cref="UnaryOp"/> would get.
/// </summary>
internal sealed class EpilogueStage
{
    /// <summary>One-element f32 divisor s of a fake-quantization, or null when this stage is not one.</summary>
    public TRef? Divisor { get; init; }

    /// <summary>One-element f32 factor d of the fake-quantization's dequantizing Mul, or null for none.</summary>
    public TRef? Dequant { get; init; }

    /// <summary>Lower clip bound of the fake-quantization.</summary>
    public float Lo { get; init; } = float.NegativeInfinity;

    /// <summary>Upper clip bound of the fake-quantization.</summary>
    public float Hi { get; init; } = float.PositiveInfinity;

    /// <summary>Addend with the output's offsets (dense or the output's strides), or null.</summary>
    public TRef? Addend { get; init; }

    /// <summary>One-element f32 factor the <see cref="Addend"/> is multiplied by before the addition (<c>y + fl(a · f)</c>), or null.</summary>
    public TRef? AddendScale { get; init; }

    /// <summary>Activation, or null.</summary>
    public UnaryKind? Activation { get; init; }

    /// <summary>First activation parameter (Clip: min, ...).</summary>
    public float Scale { get; init; } = 1;

    /// <summary>Second activation parameter (Clip: max, ...).</summary>
    public float Bias { get; init; }

    /// <summary>Profile name part, e.g. "+FakeQuant+Dequant".</summary>
    public string Label => Divisor is not null ? (Dequant is null ? "+FakeQuant" : "+FakeQuant+Dequant") : Addend is not null ? "+Add" : "+" + Activation;
}
