namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Code-block coding style flags (T.800 Table A.19).</summary>
[Flags]
internal enum CodeBlockStyles
{
    /// <summary>Default EBCOT coding.</summary>
    None = 0,

    /// <summary>Selective arithmetic coding bypass (raw significance and refinement passes after the fourth bit-plane).</summary>
    Bypass = 0x01,

    /// <summary>Context probabilities are reset after each coding pass.</summary>
    ResetContexts = 0x02,

    /// <summary>Every coding pass is terminated (one codeword segment per pass).</summary>
    TerminateEachPass = 0x04,

    /// <summary>Vertically stripe-causal context formation.</summary>
    VerticallyCausal = 0x08,

    /// <summary>Predictable termination (only affects the encoder; decoding is unchanged).</summary>
    PredictableTermination = 0x10,

    /// <summary>A segmentation symbol follows every cleanup pass.</summary>
    SegmentationSymbols = 0x20,

    /// <summary>High-throughput (HTJ2K, T.814) block coder.</summary>
    HighThroughput = 0x40,
}
