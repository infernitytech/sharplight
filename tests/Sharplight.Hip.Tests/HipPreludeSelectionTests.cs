using Sharplight.Shaders;

namespace Sharplight.Hip.Tests;

/// <summary>
/// Each kernel gets only the prelude declarations it reaches (<see cref="HipPreludeIndex"/>, #2078). The selection tests need no ROCm;
/// the comparison with the whole prelude needs hiprtc and a directory of kernels (opt-in).
/// </summary>
public sealed class HipPreludeSelectionTests
{
    private const string SlangPrelude = "#ifndef SLANG_CUDA_PRELUDE_H\n#endif\n";

    [Fact]
    public void IndexDescribesThePrelude()
    {
        Assert.True(HipPrelude.Index.Count > 500, $"{HipPrelude.Index.Count} declarations");
    }

    [Fact]
    public void AKernelWithoutPreludeNamesGetsAFractionOfThePrelude()
    {
        string source = SlangCompiler.CudaThreadsHeader + "64 1 1\n" + SlangPrelude + "extern \"C\" __global__ void k(float* y) { y[threadIdx.x] *= 2.0f; }\n";

        string hip = HipPrelude.Apply(source, select: true);
        string whole = HipPrelude.Apply(source);

        Assert.True(Lines(hip) * 5 < Lines(whole) * 1, $"{Lines(hip)} of {Lines(whole)} non-blank lines");
        // The parts around Slang's (compatibility layer, epilogue) and every conditional stay, so the text stays balanced.
        Assert.Contains("#define SL_HIP 1", hip, StringComparison.Ordinal);
        Assert.Contains("#define threadIdx (sl_thread_idx())", hip, StringComparison.Ordinal);
        Assert.Equal(Count(whole, "#if"), Count(hip, "#if"));
        Assert.Equal(Count(whole, "#endif"), Count(hip, "#endif"));
        Assert.EndsWith("extern \"C\" __global__ void k(float* y) { y[threadIdx.x] *= 2.0f; }\n", hip, StringComparison.Ordinal);
    }

    /// <summary>
    /// What a kernel names brings what it needs: functions defined by a macro invocation with pasted names (<c>make_int4(int)</c> of
    /// <c>SLANG_MAKE_VECTOR_FROM_SCALAR(int)</c>), member specializations defined outside their class (<c>WaveOpMax&lt;float&gt;::getInitial</c>)
    /// and what those refer to.
    /// </summary>
    [Fact]
    public void SelectionFollowsMacroExpansionsAndOutOfClassMembers()
    {
        string source = SlangPrelude + "extern \"C\" __global__ void k(int4* y, float* z) { y[0] = make_int4(int(0)); z[0] = WaveOpMax<float>::getInitial(z[1], true); }\n";

        string hip = HipPrelude.Apply(source, select: true);

        Assert.Contains("SLANG_MAKE_VECTOR_FROM_SCALAR(int)", hip, StringComparison.Ordinal);
        Assert.Contains("SLANG_WAVE_MAX_SPEC(float, -SLANG_INFINITY)", hip, StringComparison.Ordinal);
        Assert.Contains("struct WaveOpMax", hip, StringComparison.Ordinal);
        Assert.Contains("#define SLANG_WAVE_MAX_SPEC", hip, StringComparison.Ordinal);
        Assert.DoesNotContain("struct FixedArray", hip, StringComparison.Ordinal);
    }

    [Fact]
    public void IdentifiersSkipTheLettersOfNumbers()
    {
        const string Text = "x1 = 0x1fu + 1e-5f * _y2;";

        var names = HipPreludeIndex.Identifiers(Text).Select(r => Text[r]).ToArray();

        Assert.Equal(["x1", "_y2"], names);
    }

    /// <summary>
    /// Opt-in check of the index (after regenerating the prelude, #2078): every CUDA C++ file of <c>SHARPLIGHT_HIP_PRELUDE_CHECK_DIR</c>
    /// (kernels dumped with <c>SHARPLIGHT_CUDA_DUMP_SOURCE</c>: Slang's prelude in front) that compiles with the whole prelude compiles
    /// with its selection to the same machine code (<c>.text</c> and the kernel descriptors in <c>.rodata</c>; the code objects
    /// themselves differ in a hash of the source). <c>SHARPLIGHT_HIP_PRELUDE_CHECK_ARCH</c> picks the architecture (gfx1100). A selection
    /// hiprtc rejects is written beside its kernel as <c>&lt;kernel&gt;.selected.hip</c>.
    /// </summary>
    [Fact]
    public void SelectionCompilesToTheCodeOfTheWholePrelude()
    {
        string? directory = Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_PRELUDE_CHECK_DIR");
        Assert.SkipWhen(string.IsNullOrEmpty(directory), "SHARPLIGHT_HIP_PRELUDE_CHECK_DIR not set (opt-in check of the prelude index).");
        HipTestEnvironment.RequireHiprtc();
        string architecture = Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_PRELUDE_CHECK_ARCH") is { Length: > 0 } a ? a : "gfx1100";
        string[] options = HiprtcTranslator.Options(architecture);
        int compared = 0;
        var mismatches = new List<string>();
        foreach (string path in Directory.EnumerateFiles(directory!, "*.cu").Order(StringComparer.Ordinal))
        {
            string source = File.ReadAllText(path);
            if (!source.Contains("#ifndef SLANG_CUDA_PRELUDE_H", StringComparison.Ordinal))
            {
                continue;
            }

            byte[] whole;
            try
            {
                whole = HiprtcTranslator.Compile(HipPrelude.Apply(source), "whole.hip", options);
            }
            catch (Exception e) when (e is KernelCompilationException or FormatException)
            {
                continue; // a CUDA-only kernel, or a truncated dump
            }

            string selection = HipPrelude.Apply(source, select: true);
            try
            {
                byte[] selected = HiprtcTranslator.Compile(selection, "selected.hip", options);
                if (!HipTestEnvironment.SameMachineCode(whole, selected))
                {
                    mismatches.Add(Path.GetFileName(path) + ": other machine code");
                }
            }
            catch (KernelCompilationException e)
            {
                mismatches.Add(Path.GetFileName(path) + ": " + e.Message.Split('\n').Skip(1).FirstOrDefault());
                File.WriteAllText(Path.ChangeExtension(path, ".selected.hip"), selection);
            }

            compared++;
        }

        TestContext.Current.SendDiagnosticMessage($"{compared} kernels compared, {mismatches.Count} differ");
        Assert.True(compared > 0, "no kernel of the directory compiles with the whole prelude");
        Assert.True(mismatches.Count == 0, string.Join('\n', mismatches.Take(20)));
    }

    private static int Lines(string text) => text.Split('\n').Count(l => l.Trim().Length > 0);

    private static int Count(string text, string directive) => text.Split('\n').Count(l => l.TrimStart().StartsWith(directive, StringComparison.Ordinal));
}
