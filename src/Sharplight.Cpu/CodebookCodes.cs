using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>The <see cref="ICodebookCodes"/> widths.</summary>
internal static unsafe class CodebookCodes
{
    /// <summary>8-bit codes of 256-entry codebooks: the mask has no effect.</summary>
    internal readonly struct Full8 : ICodebookCodes
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static nuint Read(byte* codes, nint index, nuint mask) => codes[index];
    }

    /// <summary>16-bit codes of 65536-entry codebooks: the mask has no effect.</summary>
    internal readonly struct Full16 : ICodebookCodes
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static nuint Read(byte* codes, nint index, nuint mask) => ((ushort*)codes)[index];
    }

    internal readonly struct Masked8 : ICodebookCodes
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static nuint Read(byte* codes, nint index, nuint mask) => codes[index] & mask;
    }

    internal readonly struct Masked16 : ICodebookCodes
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static nuint Read(byte* codes, nint index, nuint mask) => ((ushort*)codes)[index] & mask;
    }

    internal readonly struct Masked32 : ICodebookCodes
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static nuint Read(byte* codes, nint index, nuint mask) => ((uint*)codes)[index] & mask;
    }
}
