using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>
/// The single-row matvec choices (decode steps; #1051, benchmarks §332) per Apple GPU family, then the <c>SHARPLIGHT_MTL_MV_*</c> switches
/// (<see cref="DiagnosticSwitches"/>) on top. Defaults come only from measurements on that family:
/// <list type="bullet">
/// <item>Apple10 (M5 / M6; measured on the M6): Q4_0 half-block steps and 8 SIMD-groups per row of <c>matvec_sk</c> from K = 2048 (Gemma 4
/// 12B QAT q4_0 decode kernels 53.8 → 50.9 ms per step; at K = 1024 8 SIMD-groups leave threads idle: Qwen3-0.6B's gate / up 0.84 → 1.04 ms),
/// and NVFP4 sub-block steps (#1311: Gemma 4 E4B NVFP4 GGUF dual gate / up [2560→10240] 327 → 199 µs, decode 32.2 → 45.2 tok/s at depth 512),
/// and IQ2 / IQ3 grid-format sub-block steps (#1298: dual gate / up [5120→17408] IQ2_XXS 481 → 397 µs, IQ2_S 495 → 399 µs, IQ3_XXS 496 → 457 µs),
/// and Q4_1_G64 run steps with the scale and offset on the sums (#2465, docs/benchmarks/2465.md: the decode step is memory-bound either way,
/// Qwen3-4B MLX 4-bit at depth 0 60.5 → 60.8 tok/s, GPU power 10.4 → 7.4 W),
/// and Q4_K / Q6_K run steps with the scales and mins on the sums (#2474, docs/benchmarks/2474.md: the Q4_K groups were clock-bound, the GPU
/// at P12-P13; Qwen3-4B Q4_K_M at depth 0 52 → 54 tok/s at about half the GPU power),
/// and the Q4_K / Q6_K / Q4_0 codes of those steps unpacked four at a time like Q4_1_G64's (#2478, docs/benchmarks/2478.md: Qwen3-4B
/// Q4_K_M at depth 0 54.7 → 55.1 tok/s at 9.5 → 8.0 W, a Q4_0 file 57.6 → 58.0 tok/s at 8.4 → 7.0 W),
/// and Q5_K on the same run step (#2476, docs/benchmarks/2476.md: Qwen3-4B Q5_K_M at depth 0 44.7 → 48.2 tok/s at 17.5 → 8.1 W),
/// and Q8_1_G64 / Q6_1_G64 16-weight steps with the codes unpacked four at a time and the scale and offset on the sums (#2486,
/// docs/benchmarks/2486.md: Qwen3-4B MLX 8-bit at depth 0 33.4 → 33.5 tok/s at 5.6 → 4.3 W, MLX 6-bit 43.0 → 43.4 tok/s at 10.1 → 5.9 W).</item>
/// <item>Apple7 (M1; measured on a customer's M1 Pro, #1104, benchmarks §332.1): llama.cpp's rows-per-SIMD-group <c>matvec_nr</c> for every
/// format (4 rows per SIMD-group, 2 SIMD-groups per threadgroup), single rows and the row-invariant buckets alike: Gemma 4 12B QAT q4_0 decode
/// 12.88 → 19.05 tok/s at depth 512 (KV f16; 77.0 → 52.0 ms per step, llama.cpp b12774 20.5), +42-48 % at depths 512 / 2048 with KV f16
/// and q8_0. Of the <c>matvec_sk</c> choices only Q4_0 half-block steps helped there (+10 %); 8 SIMD-groups per row cost 5-6 %.</item>
/// <item>Apple8-9 (M2-M4): the layout of before, until numbers from such a GPU choose.</item>
/// </list>
/// </summary>
internal static class MetalMatvecTuning
{
    private static int s_printed;

    /// <summary>The choices for a GPU of Apple family <paramref name="appleFamily"/> (0: unknown), switches applied.</summary>
    public static MatvecTuning For(int appleFamily)
    {
        int family = DiagnosticSwitches.MatvecFamily ?? appleFamily;
        var tuning = FamilyDefault(family);
        if (DiagnosticSwitches.MatvecRowsPerSimdgroup is { } formats)
        {
            tuning = tuning with
            {
                RowsPerSubgroupFormats = formats == "0"
                    ? new HashSet<string>()
                    : new HashSet<string>(formats.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries), StringComparer.OrdinalIgnoreCase),
            };
        }

        if (DiagnosticSwitches.MatvecNrRows is { } r0)
        {
            tuning = tuning with { RowsPerSubgroup = r0 };
        }

        if (DiagnosticSwitches.MatvecNrSimdgroups is { } nrSg)
        {
            tuning = tuning with { RowsPerSubgroupSubgroups = nrSg };
        }

        if (DiagnosticSwitches.MatvecSplitKSimdgroups is { } skSg)
        {
            if (skSg is not (0 or 1 or 2 or 4 or 8))
            {
                throw new ArgumentException($"SHARPLIGHT_MTL_MV_SK_SG={skSg}: SIMD-groups per row must be 1, 2, 4 or 8 (0: the shape rule).");
            }

            tuning = tuning with { SplitKSubgroups = skSg == 0 ? null : skSg, SplitKSubgroupsMinK = 0 };
        }

        if (DiagnosticSwitches.MatvecQ4HalfSteps is { } half)
        {
            if (half is not (0 or 1 or 2))
            {
                throw new ArgumentException($"SHARPLIGHT_MTL_MV_Q4_HALF={half}: 0 (8-weight groups), 1 (half-block steps) or 2 (half-block steps with the codes unpacked four at a time).");
            }

            tuning = tuning with { Q4HalfSteps = half };
        }

        if (DiagnosticSwitches.MatvecFp4SubBlockSteps is { } fp4)
        {
            tuning = tuning with { Fp4SubBlockSteps = fp4 };
        }

        if (DiagnosticSwitches.MatvecGridSubBlockSteps is { } iq)
        {
            tuning = tuning with { GridSubBlockSteps = iq };
        }

        if (DiagnosticSwitches.MatvecGroupRunSteps is { } runs)
        {
            if (runs is not (0 or 1 or 2 or 3))
            {
                throw new ArgumentException($"SHARPLIGHT_MTL_MV_G64_SUB={runs}: 0 (8-weight groups), 1 (run steps), 2 (run steps, scale and offset on the sums) or 3 (2 with the codes unpacked four at a time).");
            }

            tuning = tuning with { GroupRunSteps = runs };
        }

        if (DiagnosticSwitches.MatvecKQuantRunSteps is { } kq)
        {
            if (kq is not (0 or 1 or 2 or 3 or 4))
            {
                throw new ArgumentException($"SHARPLIGHT_MTL_MV_KQ_SUB={kq}: 0 (8-weight groups), 1 (run steps), 2 (run steps, scales and mins on the sums), 3 (2 with the codes unpacked four at a time) or 4 (3 with Q6_K's 32 on the sums).");
            }

            tuning = tuning with { KQuantRunSteps = kq };
        }

        if (DiagnosticSwitches.MatvecGroupByteSteps is { } bytes)
        {
            if (bytes is not (0 or 1 or 2))
            {
                throw new ArgumentException($"SHARPLIGHT_MTL_MV_G64B_SUB={bytes}: 0 (8-weight groups decoded per weight), 1 (group steps with the codes unpacked four at a time) or 2 (16-weight steps with the codes unpacked four at a time).");
            }

            tuning = tuning with { GroupByteSteps = bytes };
        }

        if (DiagnosticSwitches.MatvecExtraMacros.Count > 0)
        {
            tuning = tuning with { ExtraMacros = DiagnosticSwitches.MatvecExtraMacros };
        }

        if (DiagnosticSwitches.MatvecSwitched && Interlocked.Exchange(ref s_printed, 1) == 0)
        {
            Console.Error.WriteLine($"[mtl] matvec (Apple family {appleFamily}{(family != appleFamily ? $", defaults of family {family}" : "")}): {tuning.Describe()}");
        }

        return tuning;
    }

    /// <summary>The measured defaults of a family (see the class summary).</summary>
    public static MatvecTuning FamilyDefault(int appleFamily) => appleFamily switch
    {
        >= 10 => MatvecTuning.Default with { SplitKSubgroups = 8, SplitKSubgroupsMinK = 2048, Q4HalfSteps = 2, Fp4SubBlockSteps = true, GridSubBlockSteps = true, GroupRunSteps = 3, KQuantRunSteps = 3, GroupByteSteps = 2 },
        7 => MatvecTuning.Default with { RowsPerSubgroupFormats = new HashSet<string>(["all"], StringComparer.OrdinalIgnoreCase) },
        _ => MatvecTuning.Default,
    };
}
