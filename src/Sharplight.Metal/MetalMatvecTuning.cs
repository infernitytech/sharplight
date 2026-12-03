using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>
/// The single-row matvec choices (decode steps; #1051, benchmarks §332) per Apple GPU family, then the <c>SHARPLIGHT_MTL_MV_*</c> switches
/// (<see cref="DiagnosticSwitches"/>) on top. Defaults come only from measurements on that family:
/// <list type="bullet">
/// <item>Apple10 (M5 / M6; measured on the M6): Q4_0 half-block steps and 8 SIMD-groups per row of <c>matvec_sk</c> from K = 2048 (Gemma 4
/// 12B QAT q4_0 decode kernels 53.8 → 50.9 ms per step; at K = 1024 8 SIMD-groups leave threads idle: Qwen3-0.6B's gate / up 0.84 → 1.04 ms).</item>
/// <item>Apple7-9 (M1-M4): the layout of before, until numbers from such a GPU choose (the M1 Pro bench of #1051).</item>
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
            tuning = tuning with { Q4HalfSteps = half };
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
    public static MatvecTuning FamilyDefault(int appleFamily) => appleFamily >= 10
        ? MatvecTuning.Default with { SplitKSubgroups = 8, SplitKSubgroupsMinK = 2048, Q4HalfSteps = true }
        : MatvecTuning.Default;
}
