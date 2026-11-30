using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>Loads codebook vectors of eight values as f32 (<see cref="CodebookKernels"/>); instantiated per element type.</summary>
internal unsafe interface ICodebookValues
{
    /// <summary>The factor the loaded values lack.</summary>
    public static abstract float Scale { get; }

    /// <summary>The vectors at <paramref name="a"/> and <paramref name="b"/>, one after the other.</summary>
    public static abstract Vector512<float> Load512(byte* a, byte* b);

    /// <summary>The vector at <paramref name="a"/>.</summary>
    public static abstract Vector256<float> Load256(byte* a);

    /// <summary>The vector at <paramref name="a"/>, as its lower and upper four values.</summary>
    public static abstract (Vector128<float> Lower, Vector128<float> Upper) Load128(byte* a);
}
