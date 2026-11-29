using System.Runtime.InteropServices;

namespace Sharplight.Cpu.Tests;

/// <summary>An aligned, zeroed quantized activation row buffer of <see cref="IntDot.RowBytes"/> bytes.</summary>
internal sealed unsafe class ActivationRow : IDisposable
{
    private readonly byte* _p;

    public ActivationRow(int k)
    {
        long bytes = IntDot.RowBytes(k);
        _p = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        NativeMemory.Clear(_p, (nuint)bytes);
        Q8 = IntDot.RowAt(_p, k);
    }

    public Q8Row Q8 { get; }

    public void Dispose() => NativeMemory.AlignedFree(_p);
}
