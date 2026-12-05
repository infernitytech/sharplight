using System.Globalization;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Blocks shared by the neural vocoders and audio codecs over time-major signals <c>[T, C]</c> (#1534): the snake-activated residual block of
/// HiFi-GAN / iSTFTNet generators (Kokoro, Chatterbox / CosyVoice HiFT), the snake residual unit of the DAC-family codecs, the Hann window constant
/// of iSTFT heads.
/// </summary>
internal static class VocoderBlocks
{
    /// <summary>
    /// HiFi-GAN's <c>ResBlock1</c> with snake activations: per dilation <c>d</c>, <c>x += conv2(snake2(conv1_d(snake1(x))))</c>, where <c>conv1</c> has
    /// dilation <c>d</c> and both convolutions keep the length (symmetric padding <c>(k·d − d) / 2</c>, or, <paramref name="causal"/>, all of
    /// <c>(k − 1)·d</c> on the left).
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="kernel">The kernel size of both convolutions.</param>
    /// <param name="dilations">The dilation of each round's first convolution.</param>
    /// <param name="alpha">The snake weight name as a composite format: <c>{0}</c> = 1 or 2 (first / second activation), <c>{1}</c> = the round.</param>
    /// <param name="conv">The convolution module name, formatted as <paramref name="alpha"/>.</param>
    /// <param name="preActivation">Applied before each snake with the stage (1 or 2) and the round (Kokoro's AdaIN), or <see langword="null"/>.</param>
    /// <param name="causal">Pad on the left only (CosyVoice's causal HiFT).</param>
    public static Value SnakeResBlock(GraphBuilder b, Value x, long kernel, long[] dilations, string alpha, string conv,
        Func<Value, int, int, Value>? preActivation = null, bool causal = false)
    {
        for (int i = 0; i < dilations.Length; i++)
        {
            long d = dilations[i];
            var xt = Snake(b, x, alpha, 1, i, preActivation);
            xt = b.Conv1dModule(xt, Name(conv, 1, i), causal ? (kernel - 1) * d : ((kernel * d) - d) / 2, causal ? 0 : null, dilation: d);
            xt = Snake(b, xt, alpha, 2, i, preActivation);
            xt = b.Conv1dModule(xt, Name(conv, 2, i), causal ? kernel - 1 : (kernel - 1) / 2, causal ? 0 : null);
            x = b.Add(xt, x);
        }

        return x;
    }

    /// <summary>
    /// The DAC residual unit <c>{name}</c>: <c>x + conv2(snake2(conv1_d(snake1(x))))</c>, <c>conv1</c> with <paramref name="kernel"/> taps, dilation
    /// <paramref name="dilation"/> and "same" padding, <c>conv2</c> pointwise.
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="name">The unit's prefix (with its trailing dot): <c>{name}snake1</c>, <c>{name}conv1</c>, <c>{name}snake2</c>, <c>{name}conv2</c>.</param>
    /// <param name="dilation">The dilation of <c>conv1</c>.</param>
    /// <param name="snake">The activation from the builder, the signal and the snake module name (<c>{name}snake1</c> / <c>{name}snake2</c>):
    /// <see cref="SnakeActivation.ApplyModule"/> or <see cref="SnakeActivation.ApplyBeta(GraphBuilder, Value, string)"/>.</param>
    /// <param name="kernel">The kernel size of <c>conv1</c>.</param>
    public static Value SnakeResidualUnit(GraphBuilder b, Value x, string name, long dilation, Func<GraphBuilder, Value, string, Value> snake, long kernel = 7)
    {
        var y = b.Conv1dModule(snake(b, x, name + "snake1"), name + "conv1", (kernel - 1) * dilation / 2, dilation: dilation);
        y = b.Conv1dModule(snake(b, y, name + "snake2"), name + "conv2", 0);
        return b.Add(x, y);
    }

    /// <summary>The periodic Hann window of an iSTFT head as an f32 constant <c>[nFft]</c>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="name">The constant's name.</param>
    /// <param name="nFft">The window length.</param>
    public static Value HannWindow(GraphBuilder b, string name, int nFft) => b.Constant(name, new Shape(nFft), Window.Hann(nFft));

    private static Value Snake(GraphBuilder b, Value x, string alpha, int stage, int round, Func<Value, int, int, Value>? preActivation)
        => SnakeActivation.Apply(b, preActivation is null ? x : preActivation(x, stage, round), b.Weight(Name(alpha, stage, round)));

    private static string Name(string format, int stage, int round) => string.Format(CultureInfo.InvariantCulture, format, stage, round);
}
