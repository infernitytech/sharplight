using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>The snake activation of neural audio vocoders and codecs, <c>x + sin²(a·x) / a</c> with a per-channel <c>a</c>.</summary>
internal static class SnakeActivation
{
    /// <summary>The epsilon of the DAC-family codecs (DAC, SNAC, Higgs Audio, AudioVAE, Stable Audio's Oobleck, Qwen3-TTS, Qwen2.5-Omni) added to <c>a</c> in the reciprocal.</summary>
    public const float Epsilon = 1e-9f;

    /// <summary>Emits the activation over a time-major signal <c>[T, C]</c>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal.</param>
    /// <param name="alpha">The weight <c>[C]</c> with <c>a</c>.</param>
    /// <param name="epsilon">Added to <c>a</c> in the reciprocal (SNAC: 1e-9; the iSTFTNet generator: 0).</param>
    public static Value Apply(GraphBuilder b, Value x, Value alpha, float epsilon = 0f)
    {
        var inverse = b.Unary("Recip", epsilon == 0f ? alpha : b.Scale(alpha, 1f, epsilon));
        return b.Add(x, b.Mul(inverse, b.Unary("Square", b.Unary("Sin", b.Mul(alpha, x)))));
    }

    /// <summary>Emits the activation with the weight named <paramref name="alpha"/> and, unlike the <see cref="Value"/> overload, <see cref="Epsilon"/> by default.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="alpha">The name of the weight <c>[C]</c> with <c>a</c>.</param>
    /// <param name="epsilon">Added to <c>a</c> in the reciprocal.</param>
    public static Value Apply(GraphBuilder b, Value x, string alpha, float epsilon = Epsilon) => Apply(b, x, b.Weight(alpha), epsilon);

    /// <summary>The activation of the module <c>{module}</c> (weight <c>{module}.alpha</c>) with <see cref="Epsilon"/>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="module">The module name.</param>
    public static Value ApplyModule(GraphBuilder b, Value x, string module) => Apply(b, x, module + ".alpha");

    /// <summary>
    /// SnakeBeta with per-channel log-scale parameters <c>{module}.alpha</c> and <c>{module}.beta</c>: <c>x + sin²(e^alpha · x) / (e^beta + ε)</c>.
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="module">The module name.</param>
    public static Value ApplyBeta(GraphBuilder b, Value x, string module)
        => ApplyBeta(b, x, b.Unary("Exp", b.Weight(module + ".alpha")), b.Unary("Recip", b.Scale(b.Unary("Exp", b.Weight(module + ".beta")), 1f, Epsilon)));

    /// <summary>SnakeBeta from the already exponentiated <c>e^alpha</c> and the reciprocal <c>1 / (e^beta + ε)</c>: <c>x + sin²(e^alpha · x) · inverse</c>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The signal <c>[T, C]</c>.</param>
    /// <param name="alpha">The per-channel frequency <c>e^alpha</c>.</param>
    /// <param name="inverse">The per-channel <c>1 / (e^beta + ε)</c>.</param>
    public static Value ApplyBeta(GraphBuilder b, Value x, Value alpha, Value inverse) => b.Add(x, b.Mul(inverse, b.Unary("Square", b.Unary("Sin", b.Mul(alpha, x)))));
}
