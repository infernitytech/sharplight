namespace Sharplight.Cpu;

/// <summary>Four rows of a codebook weight with input groups of eight, as <see cref="CodebookKernels"/> reads them.</summary>
internal unsafe struct CodebookRows
{
    /// <summary>Codes of the rows ([input groups][codebooks]).</summary>
    public fixed long Codes[4];

    /// <summary>Codebook vector 0 of the rows (rows of one output group differ by their position in the entries).</summary>
    public fixed long Books[4];

    /// <summary>Input groups (the rows have eight times as many values).</summary>
    public nint Groups;

    /// <summary>Codebooks summed per group.</summary>
    public nint Codebooks;

    /// <summary>Bytes from one codebook to the next.</summary>
    public nint BookBytes;

    /// <summary>log2 of the bytes from one entry to the next.</summary>
    public int EntryShift;

    /// <summary>Largest code.</summary>
    public nuint Mask;
}
