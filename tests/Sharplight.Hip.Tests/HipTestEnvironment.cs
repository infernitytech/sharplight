namespace Sharplight.Hip.Tests;

/// <summary>Test helpers: whether hiprtc is installed (ROCm, the HIP SDK, or <c>SHARPLIGHT_HIP_RUNTIME_DIR</c>), and the code object checks.</summary>
internal static class HipTestEnvironment
{
    /// <summary>ELF machine number of AMD GPU code objects (<c>EM_AMDGPU</c>).</summary>
    public const int AmdGpuMachine = 224;

    /// <summary>Skips the test when hiprtc cannot be loaded.</summary>
    public static void RequireHiprtc()
        => Assert.SkipWhen(HiprtcTranslator.HiprtcVersion is null, "hiprtc not installed (ROCm / HIP SDK; or point SHARPLIGHT_HIP_RUNTIME_DIR at a directory with libhiprtc).");

    /// <summary>The code object of a translated kernel: the bytes after its <c>// sharplight-</c> header lines.</summary>
    public static ReadOnlySpan<byte> CodeObject(ReadOnlySpan<byte> code)
    {
        while (code.StartsWith("// sharplight-"u8))
        {
            code = code[(code.IndexOf((byte)'\n') + 1)..];
        }

        return code;
    }

    /// <summary>Asserts that <paramref name="code"/> is an AMD GPU ELF code object.</summary>
    public static void AssertAmdGpuElf(ReadOnlySpan<byte> code)
    {
        Assert.True(code.Length > 64, $"code object of {code.Length} bytes");
        Assert.Equal("\u007fELF"u8.ToArray(), code[..4].ToArray());
        Assert.Equal(AmdGpuMachine, code[18] | (code[19] << 8));
    }
}
