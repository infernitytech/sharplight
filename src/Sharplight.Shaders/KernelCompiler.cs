using System.Runtime.InteropServices;

namespace Sharplight.Shaders;

/// <summary>
/// Whether this process can compile kernels at run time: Slang's native library (<c>libslang-compiler</c>) loads. Without it (Android:
/// Slang ships no bionic build, #798) providers run only the kernels a package or the artifact store already holds, and every other
/// kernel fails with <see cref="KernelCompilerUnavailableException"/>. Probed once through an import of the library itself, so it takes
/// the same resolution as the compiler's imports (the assembly's import resolver, e.g. the C API's "next to this library", then the
/// system's search). <c>NativeLibrary.TryLoad(name, assembly, ...)</c> would not: it skips <c>SetDllImportResolver</c> callbacks (#874).
/// </summary>
internal static partial class KernelCompiler
{
    /// <summary>The name the compiler's imports load (<c>LibraryImport("slang-compiler")</c>).</summary>
    internal const string LibraryName = "slang-compiler";

    private static readonly Lazy<string?> s_unavailable = new(Probe);

    /// <summary>True when kernels can be compiled at run time.</summary>
    public static bool IsAvailable => UnavailableReason is null;

    /// <summary>Why kernels cannot be compiled at run time, or null when they can.</summary>
    public static string? UnavailableReason => Override is { } value ? (value ? null : "disabled by a test") : s_unavailable.Value;

    /// <summary>File name of the compiler library on this OS (<c>libslang-compiler.so</c>, ...).</summary>
    public static string LibraryFileName
        => OperatingSystem.IsWindows() ? LibraryName + ".dll" : OperatingSystem.IsMacOS() ? $"lib{LibraryName}.dylib" : $"lib{LibraryName}.so";

    /// <summary>Tests: forces <see cref="IsAvailable"/> (null = probe).</summary>
    internal static bool? Override { get; set; }

    private static string? Probe()
    {
        if (DiagnosticSwitches.NoKernelCompiler)
        {
            return "turned off by SHARPLIGHT_KERNEL_COMPILER=off";
        }

        try
        {
            // Stays loaded: the first compile takes it anyway.
            _ = BuildTag();
            return null;
        }
        catch (Exception error) when (error is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            return $"Slang ({LibraryFileName}) is not next to the Sharplight libraries nor on the library search path";
        }
    }

    /// <summary><c>spGetBuildTagString</c>: a call without side effects that makes the runtime resolve the library like every import.</summary>
    [LibraryImport(LibraryName, EntryPoint = "spGetBuildTagString")]
    private static partial nint BuildTag();
}
