#if SHARPLIGHT_SAMPLE_VULKAN
using System.Runtime.InteropServices;

#endif
namespace Sharplight.AndroidSample;

/// <summary>
/// The Vulkan variant's check of the kernel compiler (#1114, built with <c>-p:SharplightSampleVulkan=true</c>): whether the APK's
/// <c>libslang-compiler.so</c> loads with bionic's linker (Slang built for Android, from the opt-in package
/// Sharplight.Native.KernelCompiler.Android; SlangShaderSharp's glibc builds are dropped from android-* builds) and what the Vulkan provider
/// reports. Without a usable Vulkan device (an emulator without a Vulkan 1.3 GPU) the provider says so instead of naming the compiler.
/// </summary>
internal static class KernelCompilerReport
{
    /// <summary>The self-test's line: <c>slang=loaded|missing (...)</c> and <c>vulkan=...</c>, or <c>slang=not-referenced</c>.</summary>
    /// <returns>The text after <c>selftest kernel-compiler </c>.</returns>
    public static string Describe()
    {
#if SHARPLIGHT_SAMPLE_VULKAN
        string slang;
        try
        {
            NativeLibrary.Free(NativeLibrary.Load("libslang-compiler.so"));
            slang = "loaded";
        }
        catch (Exception e) when (e is DllNotFoundException or BadImageFormatException)
        {
            slang = "missing (" + e.Message.ReplaceLineEndings(" ") + ")";
        }

        var vulkan = new Sharplight.Vulkan.VulkanProvider().CheckAvailability();
        return $"slang={slang} vulkan={(vulkan.IsAvailable ? "available" : "unavailable")}: {vulkan.Reason.ReplaceLineEndings(" ")}";
#else
        return "slang=not-referenced (build with -p:SharplightSampleVulkan=true)";
#endif
    }
}
