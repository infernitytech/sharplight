using System.Text;
using Sharplight.Shaders;

namespace Sharplight.Hip.Tests;

/// <summary>
/// hiprtc compiles CUDA C++ through the HIP prelude into AMD GPU code objects without a GPU. Skipped without hiprtc (no agent machine
/// has ROCm installed; AMD's ROCm SDK pip packages carry it, see docs/notes/hip.md).
/// </summary>
public sealed class HiprtcTranslatorTests
{
    [Theory]
    [InlineData("gfx1100")]
    [InlineData("gfx1201")]
    public void CompilesAKernelIntoACodeObject(string architecture)
    {
        HipTestEnvironment.RequireHiprtc();
        string source = SlangCompiler.CudaThreadsHeader + "512 1 1\nextern \"C\" __global__ void k(float* y) { y[threadIdx.x] *= 2.0f; }\n";

        var code = new HiprtcTranslator(architecture).Translate("plain.cu", "k", Encoding.UTF8.GetBytes(source));

        Assert.StartsWith(SlangCompiler.CudaThreadsHeader + "512 1 1\n", Encoding.UTF8.GetString(code.AsSpan(0, 40)), StringComparison.Ordinal);
        HipTestEnvironment.AssertAmdGpuElf(HipTestEnvironment.CodeObject(code));
    }

    /// <summary>
    /// The CUDA spellings the kernels use (32-bit masks of the wave32 *_sync intrinsics, <c>__activemask</c>, <c>__dp4a</c>, vector
    /// arithmetic on <c>threadIdx</c>, shifts of a uint4 by an int4, a shared array of vectors) compile.
    /// </summary>
    [Fact]
    public void CudaSpellingsOfTheKernelsCompile()
    {
        HipTestEnvironment.RequireHiprtc();
        const string Kernel = """
            __shared__ FixedArray<float4, 64> tile;
            extern "C" __global__ void k(float* y, uint4* q, int* d)
            {
                uint idx = (blockIdx * blockDim + threadIdx).x;
                float v = y[idx];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                unsigned m = __activemask();
                if (__ballot_sync(m, v > 0.0f) == m) v = __shfl_sync(m, v, 0);
                tile[threadIdx.x % 64] = make_float4(v, v, v, v);
                __syncthreads();
                y[idx] = tile[(threadIdx.x + 1) % 64].x;
                q[idx] = q[idx] >> make_int4(4, 4, 4, 4);
                d[idx] = __dp4a(d[idx], 0x01010101, 0);
            }
            """;
        string source = SlangCompiler.CudaThreadsHeader + "64 1 1\n#ifndef SLANG_CUDA_PRELUDE_H\n#endif\n" + Kernel;

        var code = new HiprtcTranslator("gfx1100").Translate("spellings.cu", "k", Encoding.UTF8.GetBytes(source));

        HipTestEnvironment.AssertAmdGpuElf(HipTestEnvironment.CodeObject(code));
    }

    [Fact]
    public void RejectionsNameTheKernel()
    {
        HipTestEnvironment.RequireHiprtc();
        string source = SlangCompiler.CudaThreadsHeader + "64 1 1\nextern \"C\" __global__ void k(float* y) { asm volatile(\"mov.u32 %0, %%laneid;\" : \"=r\"(y)); }\n";

        var e = Assert.Throws<KernelCompilationException>(() => new HiprtcTranslator("gfx1100").Translate("ptx.cu", "k", Encoding.UTF8.GetBytes(source)));

        Assert.Contains("ptx_k.hip", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void IdentityNamesTheArchitectureAndThePrelude()
    {
        var translator = new HiprtcTranslator("gfx1201");

        Assert.Contains("|gfx1201|", translator.Id, StringComparison.Ordinal);
        Assert.EndsWith(HipPrelude.Digest, translator.Id, StringComparison.Ordinal);
        Assert.Equal(ShaderTarget.HipCode, translator.Target);
        Assert.Equal(ShaderTarget.CudaSource, translator.SourceTarget);
    }
}
