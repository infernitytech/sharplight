using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// A speech encoder that emits its part of an encode graph over time-major log-mel features (<see cref="ConformerEncoder"/>,
/// <see cref="ZapformerEncoder"/>), shared by the alignment-decoder recognizers of <see cref="ConformerAsrAdapter"/>.
/// </summary>
internal interface ISpeechEncoderGraph
{
    /// <summary>Values per output row.</summary>
    public int Hidden { get; }

    /// <summary>The rows the encoder makes of <paramref name="frames"/> feature frames (fixed or symbolic).</summary>
    /// <param name="frames">The feature frames.</param>
    public Dim Rows(Dim frames);

    /// <summary>Declares the inputs and emits the encoder; returns its output rows [rows, <see cref="Hidden"/>].</summary>
    /// <param name="b">The graph builder (the derived weights must be resolvable through it).</param>
    public Value Build(GraphBuilder b);
}
