using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>Factory for the recurrent state declarations shared by the convolution and state-space mixers (f32 unless stated).</summary>
internal static class RecurrentStates
{
    /// <summary>
    /// Causal-convolution window state <c>{group}.conv_state</c> of shape [<paramref name="window"/>, <paramref name="channels"/>], of element type
    /// <paramref name="type"/> (default f32; bf16 / f16 hold the inputs rounded to that type, #2313).
    /// </summary>
    public static StateDefinition ConvWindow(string group, int window, int channels, DataType? type = null)
        => Recurrent($"{group}.conv_state", group, new Shape(window, channels), type);

    /// <summary>
    /// Causal-convolution window state <c>{group}.{name}</c> of shape [<paramref name="window"/>, <paramref name="channels"/>], for layers with
    /// several convolutions; element type <paramref name="type"/> as in <see cref="ConvWindow(string, int, int, DataType?)"/>.
    /// </summary>
    public static StateDefinition ConvWindow(string group, string name, int window, int channels, DataType? type = null)
        => Recurrent($"{group}.{name}", group, new Shape(window, channels), type);

    /// <summary>
    /// Selective-scan state <c>{group}.ssm_state</c> of shape [<paramref name="heads"/>, <paramref name="headDim"/>, <paramref name="stateSize"/>],
    /// of element type <paramref name="type"/> (default f32; 16-bit types only for ops that support them).
    /// </summary>
    public static StateDefinition Scan(string group, long heads, long headDim, long stateSize, DataType? type = null)
        => Recurrent($"{group}.ssm_state", group, new Shape(heads, headDim, stateSize), type ?? DataType.F32);

    private static StateDefinition Recurrent(string name, string group, Shape shape, DataType? type = null)
        => new() { Name = name, Type = type ?? DataType.F32, Shape = shape, Kind = StateKind.Recurrent, Group = group };
}
