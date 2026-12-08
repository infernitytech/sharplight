using System.Runtime.InteropServices;

namespace Sharplight.Cpu;

/// <summary>
/// Finds Sharplight's native CPU library (<c>native/sharplight_cpu</c>): <c>libsharplight_cpu.dylib</c> on osx-arm64 (the SME int8 kernel,
/// <see cref="SmeInt8"/>, #1803), <c>libsharplight_cpu.so</c> on linux-x64 (the AMX int8 / bf16 kernels, <see cref="AmxGemm"/>, #2036).
/// Loaded once per process with <see cref="NativeLibrary"/> (no import resolver, NativeAOT-safe); the kernels are called through function
/// pointers from <see cref="NativeLibrary.GetExport"/>.
/// </summary>
internal static class NativeCpuLibrary
{
    private static readonly Lazy<(nint Handle, string? Error)> s_library = new(Load);

    /// <summary>The library's file name on this platform, or null where none is built.</summary>
    public static string? FileName { get; } = RuntimeInformation.ProcessArchitecture switch
    {
        Architecture.Arm64 when OperatingSystem.IsMacOS() => "libsharplight_cpu.dylib",
        Architecture.X64 when OperatingSystem.IsLinux() => "libsharplight_cpu.so",
        _ => null,
    };

    /// <summary>Opens the library and checks its ABI version; returns why it cannot be used, or null with its handle.</summary>
    public static string? TryOpen(out nint library)
    {
        (library, string? error) = s_library.Value;
        return error;
    }

    /// <summary>The library's ABI version the managed callers are written for (<c>SLCPU_ABI_VERSION</c>).</summary>
    public const int AbiVersion = 1;

    private static (nint, string?) Load()
    {
        if (FileName is not { } name)
        {
            return (0, "the native CPU library exists for osx-arm64 and linux-x64 only");
        }

        if (!TryLoad(name, out nint library))
        {
            return (0, $"{name} was not found (native/sharplight_cpu/build.sh builds it)");
        }

        if (!NativeLibrary.TryGetExport(library, "slcpu_abi_version", out nint abi))
        {
            return (0, $"{name} lacks slcpu_abi_version");
        }

        int version;
        unsafe
        {
            version = ((delegate* unmanaged<int>)abi)();
        }

        return version == AbiVersion ? (library, null) : (0, $"{name} has ABI version {version}, expected {AbiVersion}");
    }

    private static bool TryLoad(string name, out nint library)
    {
        // NuGet's runtime asset probing (deps.json), then the application folder (RID builds put it there flat, RID-less builds in
        // runtimes/<rid>/native), then on macOS the folder of the image calling dlopen: under NativeAOT that is the application or the C API
        // library itself (libSharplight.Native.dylib, whose package ships it beside, packaging/c-api/package.sh).
        if (NativeLibrary.TryLoad(name, typeof(NativeCpuLibrary).Assembly, null, out library))
        {
            return true;
        }

        string rid = OperatingSystem.IsMacOS() ? "osx-arm64" : "linux-x64";
        string folder = AppContext.BaseDirectory;
        foreach (string candidate in new[] { Path.Combine(folder, name), Path.Combine(folder, "runtimes", rid, "native", name) })
        {
            if (File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out library))
            {
                return true;
            }
        }

        return OperatingSystem.IsMacOS() && NativeLibrary.TryLoad("@loader_path/" + name, out library);
    }
}
