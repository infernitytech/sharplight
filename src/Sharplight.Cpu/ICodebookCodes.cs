namespace Sharplight.Cpu;

/// <summary>Reads the codes of a codebook weight (<see cref="CodebookKernels"/>); instantiated per code width.</summary>
internal unsafe interface ICodebookCodes
{
    /// <summary>Code <paramref name="index"/> of <paramref name="codes"/>, limited to <paramref name="mask"/>.</summary>
    public static abstract nuint Read(byte* codes, nint index, nuint mask);
}
