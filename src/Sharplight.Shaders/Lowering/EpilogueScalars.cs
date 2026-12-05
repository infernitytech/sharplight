using System.Globalization;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The one-element f32 constants of a generated CUDA store epilogue (the QDQ scales, #1692) and the rounded reciprocals of its
/// <c>div_rc</c> divisors, passed as 32-bit float kernel arguments (<c>c0</c>, <c>c1</c>, ... after the kernel's own scalars) instead of
/// source literals (#1740): epilogues of the same expression shape then compile to one kernel whatever their scales are. Each constant
/// value takes its own slot in order of first use (equal values of different constants too), so the source depends only on the graph's
/// structure.
/// </summary>
internal sealed class EpilogueScalars
{
    private readonly Dictionary<(Value Value, bool Reciprocal), int> _index = [];
    private readonly List<float> _values = [];

    /// <summary>The scalars in argument order.</summary>
    public IReadOnlyList<float> Values => _values;

    /// <summary>The name of the parameter holding <paramref name="v"/>'s value (a one-element f32 constant).</summary>
    public string Of(Value v) => Slot(v, false, Read(v));

    /// <summary>The name of the parameter holding the single-precision reciprocal of <paramref name="v"/>'s value, rounded once.</summary>
    public string ReciprocalOf(Value v) => Slot(v, true, 1f / Read(v));

    /// <summary>The struct fields of the scalars (<c>float c0; float c1; </c>), declared after the kernel's other 32-bit scalars.</summary>
    public string Fields => string.Concat(_values.Select((_, i) => string.Create(CultureInfo.InvariantCulture, $"float c{i}; ")));

    /// <summary>The epilogue function's parameters for the scalars (<c>, float c0, float c1</c>).</summary>
    public string Parameters => string.Concat(_values.Select((_, i) => string.Create(CultureInfo.InvariantCulture, $", float c{i}")));

    /// <summary>The call arguments reading the scalars from the kernel's parameter struct <c>p</c> (<c>, p.c0, p.c1</c>).</summary>
    public string Reads => string.Concat(_values.Select((_, i) => string.Create(CultureInfo.InvariantCulture, $", p.c{i}")));

    /// <summary>The launch arguments of the scalars, in the order of their fields.</summary>
    public KernelArg[] Args => [.. _values.Select(f => (KernelArg)new FloatArg(f))];

    private static float Read(Value v) => BitConverter.ToSingle(v.ConstantData!);

    private string Slot(Value v, bool reciprocal, float value)
    {
        if (!_index.TryGetValue((v, reciprocal), out int i))
        {
            i = _values.Count;
            _index[(v, reciprocal)] = i;
            _values.Add(value);
        }

        return "c" + i.ToString(CultureInfo.InvariantCulture);
    }
}
