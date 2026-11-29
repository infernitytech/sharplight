namespace Sharplight.Import.HuggingFace;

/// <summary>The procedural codebook of an EXL3 module (exllamav3 <c>decode_3inst&lt;cb&gt;</c>; see <see cref="HfExl3Weights"/>).</summary>
internal enum HfExl3Codebook
{
    /// <summary>The default 3INST codebook (no marker tensor).</summary>
    ThreeInst,

    /// <summary>The MCG codebook (<c>X.mcg</c> marker).</summary>
    Mcg,

    /// <summary>The MUL1 codebook (<c>X.mul1</c> marker), the only one with half-integer bitrates.</summary>
    Mul1,
}
