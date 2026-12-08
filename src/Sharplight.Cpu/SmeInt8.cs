using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The SME int8 GEMM of Apple M4 and later (#1803): <c>svmopa_za32_s8</c> on the SME unit sums int8 · int8 products in int32 over all of K at
/// ~4.4 TOP/s from one thread on the M6, against ~3.5 TOP/s for the NEON <c>sdot</c> tiles on every core. .NET 11 has no SME intrinsics, so
/// the kernel is C in Sharplight's native CPU library (<c>native/sharplight_cpu</c>, <c>libsharplight_cpu.dylib</c>, osx-arm64 only), found
/// like the other native libraries (NuGet <c>runtimes/osx-arm64/native</c>, the application folder) and called through function pointers
/// (no import resolver, NativeAOT-safe). Missing library, a CPU without SME or <c>SHARPLIGHT_CPU_SME_INT8=0</c>: <see cref="Available"/> is
/// false and the managed kernels run. Used by <see cref="DynamicInt8MatMulOp"/> as its column share beside the <c>sdot</c> tiles.
/// </summary>
/// <remarks>
/// Layouts (<c>native/sharplight_cpu/include/sharplight_cpu.h</c>): A and B are packed as [ceil(rows / 32)][K / 4][32][4] int8; the kernel
/// writes f32 sums (int32 converted once) for rows below M and a range of columns.
/// </remarks>
internal static unsafe class SmeInt8
{
    /// <summary>The ABI version the kernels below are written for (<c>SLCPU_ABI_VERSION</c>).</summary>
    public const int AbiVersion = 1;

    /// <summary>Rows and columns per packed block (two 64-byte streaming vectors of int32 lanes).</summary>
    public const int Block = 32;

    /// <summary>Largest K: |Σ| ≤ 128 · 128 · K stays below 2^31 (<c>SLCPU_MAX_K</c>).</summary>
    public const long MaxK = 131072;

    private const string FileName = "libsharplight_cpu.dylib";

    private static readonly delegate* unmanaged<sbyte*, long, int, int, sbyte*, void> s_packB;
    private static readonly delegate* unmanaged<sbyte*, int, int, sbyte*, int, int, float*, long, void> s_gemm;

    /// <summary>Whether the native SME kernel can be called (see the class summary).</summary>
    public static bool Available { get; }

    /// <summary>Why <see cref="Available"/> is false (null when it is true).</summary>
    public static string? UnavailableReason { get; }

    static SmeInt8()
    {
        UnavailableReason = Load(out nint library);
        if (UnavailableReason is null)
        {
            s_packB = (delegate* unmanaged<sbyte*, long, int, int, sbyte*, void>)NativeLibrary.GetExport(library, "slcpu_sme_pack_b");
            s_gemm = (delegate* unmanaged<sbyte*, int, int, sbyte*, int, int, float*, long, void>)NativeLibrary.GetExport(library, "slcpu_sme_gemm_s8");
            Available = true;
        }
    }

    /// <summary>Bytes of <paramref name="rows"/> rows of <paramref name="k"/> values in the packed layout.</summary>
    public static long PackedBytes(long rows, long k) => (rows + Block - 1) / Block * Block * k;

    /// <summary>
    /// Writes row <paramref name="row"/>'s <paramref name="k"/> int8 codes into the packed A layout at <paramref name="dst"/> (the start of the
    /// packed matrix): 4-byte groups at a stride of 128 bytes.
    /// </summary>
    public static void PackRow(sbyte* codes, long row, long k, sbyte* dst)
    {
        int* d = (int*)(dst + row / Block * Block * k + row % Block * 4);
        int* s = (int*)codes;
        long steps = k / 4;
        for (long g = 0; g < steps; g++)
        {
            d[g * Block] = s[g];
        }
    }

    /// <summary>Packs <paramref name="n"/> weight rows of <paramref name="k"/> codes (row j at <paramref name="w"/> + j · <paramref name="ldw"/>) as B.</summary>
    public static void PackB(sbyte* w, long ldw, int n, int k, sbyte* dst)
    {
        s_packB(w, ldw, n, k, dst);
    }

    /// <summary>
    /// c[i · ldc + j] = Σ A[i, ·] · B[j, ·] for rows i &lt; <paramref name="m"/> and columns j in [<paramref name="n0"/>, <paramref name="n1"/>)
    /// (<paramref name="n0"/> a multiple of <see cref="Block"/>), summed in int32 and converted to f32 once; one thread, one streaming-mode entry.
    /// </summary>
    public static void Gemm(sbyte* a, int m, int k, sbyte* b, int n0, int n1, float* c, long ldc)
    {
        s_gemm(a, m, k, b, n0, n1, c, ldc);
    }

    private static string? Load(out nint library)
    {
        library = 0;
        if (FeatureToggles.ReadBool("SHARPLIGHT_CPU_SME_INT8") is false)
        {
            return "SHARPLIGHT_CPU_SME_INT8=0";
        }

        if (!OperatingSystem.IsMacOS() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            return "the SME kernel exists for osx-arm64 only";
        }

        if (HostCpuInfo.SysctlInt("hw.optional.arm.FEAT_SME") != 1)
        {
            return "the CPU has no SME (hw.optional.arm.FEAT_SME)";
        }

        if (!TryLoad(out library))
        {
            return $"{FileName} was not found (native/sharplight_cpu/build.sh builds it)";
        }

        if (!NativeLibrary.TryGetExport(library, "slcpu_abi_version", out nint abi)
            || !NativeLibrary.TryGetExport(library, "slcpu_sme_vector_bytes", out nint vectorBytes)
            || !NativeLibrary.TryGetExport(library, "slcpu_sme_pack_b", out _)
            || !NativeLibrary.TryGetExport(library, "slcpu_sme_gemm_s8", out _))
        {
            return $"{FileName} lacks the SME entry points";
        }

        int version = ((delegate* unmanaged<int>)abi)();
        if (version != AbiVersion)
        {
            return $"{FileName} has ABI version {version}, expected {AbiVersion}";
        }

        int bytes = ((delegate* unmanaged<int>)vectorBytes)();
        return bytes == 2 * Block ? null : $"the kernel needs 64-byte streaming vectors, the CPU has {bytes}";
    }

    private static bool TryLoad(out nint library)
    {
        // NuGet's runtime asset probing (deps.json), then the application folder (osx-arm64 builds put it there flat, RID-less builds in
        // runtimes/osx-arm64/native), then the folder of the image calling dlopen: under NativeAOT that is the application or the C API
        // library itself (libSharplight.Native.dylib, whose package ships it beside, packaging/c-api/package.sh).
        if (NativeLibrary.TryLoad(FileName, typeof(SmeInt8).Assembly, null, out library))
        {
            return true;
        }

        string folder = AppContext.BaseDirectory;
        foreach (string candidate in new[] { Path.Combine(folder, FileName), Path.Combine(folder, "runtimes", "osx-arm64", "native", FileName) })
        {
            if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out library))
            {
                return true;
            }
        }

        return NativeLibrary.TryLoad("@loader_path/" + FileName, out library);
    }
}
