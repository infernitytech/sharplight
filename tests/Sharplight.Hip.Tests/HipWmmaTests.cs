using Sharplight.Shaders;

namespace Sharplight.Hip.Tests;

/// <summary>
/// The WMMA forms of the cooperative-matrix fragments (<c>hip_wmma.slang</c>, #2076) and their MFMA forms on CDNA (<c>hip_mfma.slang</c>,
/// #2392): a kernel with every product of <c>cuda_mma.slang</c> (f16, bf16, int8; E4M3 on RDNA 4 and gfx950, a trap elsewhere) compiles
/// through Slang (with <c>SL_TARGET_HIP</c>) and hiprtc for RDNA 3, RDNA 3.5, RDNA 4 and CDNA 1-4. Compile only: the numbers need an AMD GPU
/// (the register exchanges are checked by tools/hip/wmma_exchange_check.py and tools/hip/mfma_exchange_check.py). Skipped without hiprtc.
/// </summary>
public sealed class HipWmmaTests
{
    private const string Kernel = """
        #include "cuda_mma.slang"
        #ifndef SL_TARGET_HIP
        #error the HIP target compiles with SL_TARGET_HIP
        #endif
        groupshared half sh[256];
        groupshared uint16_t sb[256];
        groupshared uint s8[128];

        [shader("compute")]
        [numthreads(32, 1, 1)]
        void main(uint3 t : SV_GroupThreadID, uniform float* outF, uniform int* outI)
        {
            for (uint i = t.x; i < 256; i += 32)
            {
                sh[i] = half(float(i) * 0.01);
                sb[i] = uint16_t(0x3F80 + i);
                if (i < 128) s8[i] = i * 0x01030507u;
            }
            GroupMemoryBarrierWithGroupSync();
            CuAccF f = CuAccF(0.5);
            f = coopMatMulAdd<float, false>(CuA16.Load<CoopMatMatrixLayout.RowMajor>(sh, 0, 16), CuB16.Load<CoopMatMatrixLayout.ColumnMajor>(sh, 0, 16), f);
            f = coopMatMulAdd<float, false>(CuA16.Load<CoopMatMatrixLayout.ColumnMajor>(sh, 0, 16), CuB16.Load<CoopMatMatrixLayout.RowMajor>(sh, 0, 16), f);
            f = coopMatMulAdd<float, false>(CuA16bf.Load<CoopMatMatrixLayout.RowMajor>(sb, 0, 16), CuB16bf.Load<CoopMatMatrixLayout.RowMajor>(sb, 0, 16), f);
        #if WITH_E4M3
            f = coopMatMulAdd<float, false>(CuA8f.Load<CoopMatMatrixLayout.RowMajor>(s8, 0, 8), CuB8f.Load<CoopMatMatrixLayout.ColumnMajor>(s8, 0, 8), f);
        #endif
            CuAccI a = CuAccI(1);
            a = coopMatMulAdd<int, false>(CuA8i.Load<CoopMatMatrixLayout.RowMajor>(s8, 0, 8), CuB8i.Load<CoopMatMatrixLayout.ColumnMajor>(s8, 0, 8), a);
            float s = 0.0;
            int si = 0;
            for (uint e = 0; e < 8; e++)
            {
                s += f[e];
                si += a[e];
            }
            outF[t.x] = s;
            outI[t.x] = si;
        }
        """;

    [Theory]
    [InlineData("gfx1100", false)]
    [InlineData("gfx1151", false)]
    [InlineData("gfx1201", true)]
    [InlineData("gfx908", false)]
    [InlineData("gfx90a", false)]
    [InlineData("gfx942", false)]
    [InlineData("gfx950", true)]
    public void EveryFragmentProductCompiles(string architecture, bool e4m3)
    {
        HipTestEnvironment.RequireHiprtc();
        using var compiler = new SlangCompiler(new HiprtcTranslator(architecture));

        var kernel = compiler.Compile("hip_wmma_products.slang", Kernel, "main", ShaderTarget.HipCode,
            new Dictionary<string, string> { ["WITH_E4M3"] = e4m3 ? "1" : "0" }, null,
            TestContext.Current.CancellationToken);

        HipTestEnvironment.AssertAmdGpuElf(HipTestEnvironment.CodeObject(kernel.Code));
    }
}
