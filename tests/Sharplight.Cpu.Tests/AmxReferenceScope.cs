namespace Sharplight.Cpu.Tests;

/// <summary>
/// Where no native int8 kernel is available on this host (no SME, no AMX), routes <see cref="AmxGemm"/>'s int8 GEMM to the library's scalar
/// form of the AMX kernel for the scope (<see cref="AmxGemm.UseReferenceKernel"/>, linux-x64 with the library built), so the AMX layouts,
/// packing and <see cref="DynamicInt8MatMulOp"/>'s share slicing run without AMX hardware. Use it only in the non-parallel collection.
/// </summary>
internal sealed class AmxReferenceScope : IDisposable
{
    private readonly Action? _restore;

    private AmxReferenceScope(Action? restore)
    {
        _restore = restore;
    }

    /// <summary>Whether the scope switched to the reference kernel (false: a real kernel, or none at all).</summary>
    public bool OnReference => _restore != null;

    /// <summary>Starts the scope (a no-op where a native kernel is available or the library is missing).</summary>
    public static AmxReferenceScope Begin() => new(NativeInt8.Available ? null : AmxGemm.UseReferenceKernel());

    /// <inheritdoc/>
    public void Dispose() => _restore?.Invoke();
}
