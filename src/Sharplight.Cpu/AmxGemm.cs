using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The AMX GEMMs of Intel Xeon 4th gen (Sapphire Rapids) and later (#2036): <c>tdpbssd</c> (int8 · int8 summed in int32) and
/// <c>tdpbf16ps</c> (bf16 · bf16 summed in f32) on the per-core tile unit, four 16x16 accumulator tiles = 32x32 outputs per K step of 64
/// int8 / 32 bf16 values. .NET 11 has no AMX intrinsics, so the kernels are C in Sharplight's native CPU library (<c>native/sharplight_cpu</c>,
/// <c>libsharplight_cpu.so</c>, linux-x64), found by <see cref="NativeCpuLibrary"/> and called through function pointers. Linux grants
/// the tile state only on request (<c>arch_prctl(ARCH_REQ_XCOMP_PERM)</c>, process-wide, <c>slcpu_amx_init</c> once here); each GEMM call
/// loads its tile configuration on the calling thread and releases it. Missing library, a CPU without AMX, a refused permission or
/// <c>SHARPLIGHT_CPU_AMX=0</c>: <see cref="Int8Available"/> / <see cref="Bf16Available"/> are false and the managed kernels run.
/// </summary>
/// <remarks>
/// Layouts (<c>native/sharplight_cpu/include/sharplight_cpu.h</c>; kp = K rounded up to 64 int8 / 32 bf16 values, zero past K): A is
/// row-major [ceil(M / 32) · 32][kp], B per 16-column panel [kp / 4][16][4] int8 or [kp / 2][16][2] bf16 (columns past N zero). The kernels
/// write f32 sums for rows below M and a range of columns starting at a multiple of <see cref="Block"/>.
/// </remarks>
internal static unsafe class AmxGemm
{
    /// <summary>Rows and columns per output block (two 16x16 tiles each way).</summary>
    public const int Block = 32;

    /// <summary>Largest int8 K: |Σ| ≤ 128 · 128 · K stays below 2^31 (<c>SLCPU_MAX_K</c>).</summary>
    public const long MaxK = 131072;

    private const int FeatureInt8 = 2;
    private const int FeatureBf16 = 4;

    private static delegate* unmanaged<sbyte*, long, int, int, sbyte*, void> s_packBS8;
    private static delegate* unmanaged<sbyte*, int, int, sbyte*, int, int, float*, long, void> s_gemmS8;
    private static readonly delegate* unmanaged<float*, long, int, int, ushort*, void> s_packABf16;
    private static readonly delegate* unmanaged<ushort*, long, int, int, ushort*, void> s_packBBf16;
    private static readonly delegate* unmanaged<float*, long, int, int, ushort*, void> s_packBBf16F32;
    private static readonly delegate* unmanaged<ushort*, int, int, ushort*, int, int, float*, long, void> s_gemmBf16;

    /// <summary>Whether the int8 kernel can be called (see the class summary).</summary>
    public static bool Int8Available { get; private set; }

    /// <summary>Whether the bf16 kernel can be called (see the class summary).</summary>
    public static bool Bf16Available { get; }

    /// <summary>Why <see cref="Int8Available"/> is false (null when it is true).</summary>
    public static string? UnavailableReason { get; }

    static AmxGemm()
    {
        UnavailableReason = Load(out nint library, out int features);
        if (UnavailableReason is null)
        {
            s_packBS8 = (delegate* unmanaged<sbyte*, long, int, int, sbyte*, void>)NativeLibrary.GetExport(library, "slcpu_amx_pack_b_s8");
            s_gemmS8 = (delegate* unmanaged<sbyte*, int, int, sbyte*, int, int, float*, long, void>)NativeLibrary.GetExport(library, "slcpu_amx_gemm_s8");
            s_packABf16 = (delegate* unmanaged<float*, long, int, int, ushort*, void>)NativeLibrary.GetExport(library, "slcpu_amx_pack_a_bf16");
            s_packBBf16 = (delegate* unmanaged<ushort*, long, int, int, ushort*, void>)NativeLibrary.GetExport(library, "slcpu_amx_pack_b_bf16");
            s_packBBf16F32 = (delegate* unmanaged<float*, long, int, int, ushort*, void>)NativeLibrary.GetExport(library, "slcpu_amx_pack_b_bf16_f32");
            s_gemmBf16 = (delegate* unmanaged<ushort*, int, int, ushort*, int, int, float*, long, void>)NativeLibrary.GetExport(library, "slcpu_amx_gemm_bf16");
            Int8Available = (features & FeatureInt8) != 0;
            Bf16Available = (features & FeatureBf16) != 0;
            if (!Int8Available)
            {
                UnavailableReason = "the CPU has no AMX-INT8";
            }
        }
    }

    /// <summary>K of the int8 layouts (a multiple of 64).</summary>
    public static long PaddedKS8(long k) => (k + 63) & ~63L;

    /// <summary>K of the bf16 layouts (a multiple of 32).</summary>
    public static long PaddedKBf16(long k) => (k + 31) & ~31L;

    /// <summary>Bytes of <paramref name="rows"/> rows (A) or columns (B) of <paramref name="k"/> int8 values in the packed layouts.</summary>
    public static long PackedBytesS8(long rows, long k) => (rows + Block - 1) / Block * Block * PaddedKS8(k);

    /// <summary>Bytes of <paramref name="rows"/> rows (A) or columns (B) of <paramref name="k"/> bf16 values in the packed layouts.</summary>
    public static long PackedBytesBf16(long rows, long k) => (rows + Block - 1) / Block * Block * PaddedKBf16(k) * 2;

    /// <summary>
    /// Writes row <paramref name="row"/>'s <paramref name="k"/> int8 codes into the packed A layout at <paramref name="dst"/> (the start of the
    /// packed matrix), zeros up to the padded K. Rows past M need not be written: their outputs are never stored.
    /// </summary>
    public static void PackRowS8(sbyte* codes, long row, long k, sbyte* dst)
    {
        long kp = PaddedKS8(k);
        sbyte* d = dst + row * kp;
        Buffer.MemoryCopy(codes, d, k, k);
        new Span<sbyte>(d + k, (int)(kp - k)).Clear();
    }

    /// <summary>Packs <paramref name="n"/> weight rows of <paramref name="k"/> int8 codes (row j at <paramref name="w"/> + j · <paramref name="ldw"/>) as B.</summary>
    public static void PackBS8(sbyte* w, long ldw, int n, int k, sbyte* dst)
    {
        s_packBS8(w, ldw, n, k, dst);
    }

    /// <summary>
    /// c[i · ldc + j] = Σ A[i, ·] · B[j, ·] for rows i &lt; <paramref name="m"/> and columns j in [<paramref name="n0"/>, <paramref name="n1"/>)
    /// (<paramref name="n0"/> a multiple of <see cref="Block"/>), summed in int32 and converted to f32 once; on the calling thread.
    /// </summary>
    public static void GemmS8(sbyte* a, int m, int k, sbyte* b, int n0, int n1, float* c, long ldc)
    {
        s_gemmS8(a, m, k, b, n0, n1, c, ldc);
    }

    /// <summary>Packs <paramref name="m"/> f32 rows (row i at <paramref name="a"/> + i · <paramref name="lda"/>) as bf16 A (rounded to nearest even).</summary>
    public static void PackABf16(float* a, long lda, int m, int k, ushort* dst)
    {
        s_packABf16(a, lda, m, k, dst);
    }

    /// <summary>Packs <paramref name="n"/> bf16 weight rows as B.</summary>
    public static void PackBBf16(ushort* w, long ldw, int n, int k, ushort* dst)
    {
        s_packBBf16(w, ldw, n, k, dst);
    }

    /// <summary>Packs <paramref name="n"/> f32 weight rows as bf16 B (rounded to nearest even).</summary>
    public static void PackBBf16(float* w, long ldw, int n, int k, ushort* dst)
    {
        s_packBBf16F32(w, ldw, n, k, dst);
    }

    /// <summary>As <see cref="GemmS8"/> for bf16 operands: the tile unit sums the products in f32.</summary>
    public static void GemmBf16(ushort* a, int m, int k, ushort* b, int n0, int n1, float* c, long ldc)
    {
        s_gemmBf16(a, m, k, b, n0, n1, c, ldc);
    }

    /// <summary>
    /// Tests on CPUs without AMX: routes <see cref="GemmS8"/> to the library's scalar form of the same kernel
    /// (<c>slcpu_amx_reference_gemm_s8</c>, same packed layouts) and makes <see cref="Int8Available"/> true, so the callers' packing, slicing
    /// and offsets run as on AMX. Returns the action that restores the previous state, or null when the library cannot be opened (not linux-x64,
    /// not built) or real AMX is present (then nothing changes). Not thread-safe: for tests in the non-parallel collection only.
    /// </summary>
    internal static Action? UseReferenceKernel()
    {
        if (Int8Available || NativeCpuLibrary.TryOpen(out nint library) is not null
            || !NativeLibrary.TryGetExport(library, "slcpu_amx_reference_gemm_s8", out nint reference)
            || !NativeLibrary.TryGetExport(library, "slcpu_amx_pack_b_s8", out nint pack))
        {
            return null;
        }

        var savedPack = s_packBS8;
        var savedGemm = s_gemmS8;
        s_packBS8 = (delegate* unmanaged<sbyte*, long, int, int, sbyte*, void>)pack;
        s_gemmS8 = (delegate* unmanaged<sbyte*, int, int, sbyte*, int, int, float*, long, void>)reference;
        Int8Available = true;
        return () =>
        {
            s_packBS8 = savedPack;
            s_gemmS8 = savedGemm;
            Int8Available = false;
        };
    }

    private static string? Load(out nint library, out int features)
    {
        library = 0;
        features = 0;
        if (FeatureToggles.ReadBool("SHARPLIGHT_CPU_AMX") is false)
        {
            return "SHARPLIGHT_CPU_AMX=0";
        }

        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
        {
            return "the AMX kernels exist for linux-x64 only";
        }

        if (NativeCpuLibrary.TryOpen(out library) is { } error)
        {
            return error;
        }

        string[] exports = ["slcpu_amx_features", "slcpu_amx_init", "slcpu_amx_pack_b_s8", "slcpu_amx_gemm_s8", "slcpu_amx_pack_a_bf16",
            "slcpu_amx_pack_b_bf16", "slcpu_amx_pack_b_bf16_f32", "slcpu_amx_gemm_bf16"];
        foreach (string export in exports)
        {
            if (!NativeLibrary.TryGetExport(library, export, out _))
            {
                return $"{NativeCpuLibrary.FileName} lacks {export}";
            }
        }

        features = ((delegate* unmanaged<int>)NativeLibrary.GetExport(library, "slcpu_amx_features"))();
        if ((features & (FeatureInt8 | FeatureBf16)) == 0)
        {
            return "the CPU has no AMX (CPUID leaf 7, tile state in XCR0)";
        }

        int init = ((delegate* unmanaged<int>)NativeLibrary.GetExport(library, "slcpu_amx_init"))();
        return init == 0 ? null : $"Linux refused the AMX tile state (arch_prctl ARCH_REQ_XCOMP_PERM: errno {-init})";
    }
}
