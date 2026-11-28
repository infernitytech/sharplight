using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Cuda;

/// <summary>
/// The compilation cache of a profile device that produces the architecture's cubins (<see cref="CudaProfileDevice"/>): serves a kernel's
/// PTX (<c>kernel/X</c>) only when its cubin (<c>cubin-arch/X</c>) is stored as well, so every other kernel is translated again and NVRTC
/// compiles its cubin next to the PTX (<see cref="NvrtcTranslator.ArchCubins"/>). Everything else goes to the wrapped cache.
/// </summary>
/// <param name="inner">The model-level cache of the compilation.</param>
internal sealed class ArchCubinCache(ICompilationCache inner) : ICompilationCache
{
    public bool TryGet(string key, out ReadOnlyMemory<byte> data)
    {
        if (key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)
            && !inner.TryGet(CudaCodeGenerator.ArchCubinKeyPrefix + key[SlangCompiler.KernelKeyPrefix.Length..], out _))
        {
            data = default;
            return false;
        }

        return inner.TryGet(key, out data);
    }

    public void Put(string key, ReadOnlyMemory<byte> data) => inner.Put(key, data);
}
