using System.Reflection;
using System.Runtime.InteropServices;

namespace Sharplight.Hip.Interop;

/// <summary>
/// Locates the HIP runtime (<c>libamdhip64.so</c> / <c>amdhip64_*.dll</c>) and the runtime compiler hiprtc for the
/// <see cref="LibraryImportAttribute"/> declarations of <see cref="HipApi"/> and <see cref="HiprtcApi"/>. Directories searched, in
/// order: <see cref="HipProviderOptions.RuntimeDirectory"/> (or <c>SHARPLIGHT_HIP_RUNTIME_DIR</c>), <c>$ROCM_PATH/lib</c> (Windows:
/// <c>%HIP_PATH%\bin</c>), <c>/opt/rocm/lib</c>, then the loader's default search. ROCm 7 is tried before ROCm 6. Configured once per
/// process: the libraries stay loaded.
/// </summary>
internal static class HipLibraries
{
    /// <summary>Library name of the HIP runtime in the imports.</summary>
    public const string Runtime = "sharplight-hip-runtime";

    /// <summary>Library name of hiprtc in the imports.</summary>
    public const string Rtc = "sharplight-hip-rtc";

    private static readonly Lock s_gate = new();
    private static bool s_registered;
    private static bool s_resolved;
    private static string? s_runtimeDirectory;
    private static volatile string? s_rtcPath;

    /// <summary>Sets the directory searched first; throws when the libraries were already searched with another one.</summary>
    /// <param name="runtimeDirectory">The directory, or null to keep the default search.</param>
    /// <exception cref="InvalidOperationException">The libraries were already searched with another directory.</exception>
    public static void Configure(string? runtimeDirectory)
    {
        lock (s_gate)
        {
            if (string.IsNullOrWhiteSpace(runtimeDirectory))
            {
                return;
            }

            if (s_resolved && !string.Equals(runtimeDirectory, s_runtimeDirectory, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"HipProviderOptions.RuntimeDirectory '{runtimeDirectory}' comes too late: the HIP libraries were already searched ({s_runtimeDirectory ?? "the default directories"}) and stay for the process.");
            }

            s_runtimeDirectory = runtimeDirectory;
        }
    }

    /// <summary>Registers the resolver of the imports; idempotent.</summary>
    public static void EnsureResolver()
    {
        lock (s_gate)
        {
            if (s_registered)
            {
                return;
            }

            NativeLibrary.SetDllImportResolver(typeof(HipLibraries).Assembly, Resolve);
            s_registered = true;
        }
    }

    private static string[] RuntimeNames => OperatingSystem.IsWindows()
        ? ["amdhip64_7.dll", "amdhip64_6.dll"]
        : ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"];

    private static string[] RtcNames => OperatingSystem.IsWindows()
        ? ["hiprtc0700.dll", "hiprtc0605.dll", "hiprtc0604.dll", "hiprtc0603.dll", "hiprtc0602.dll", "hiprtc0601.dll", "hiprtc0600.dll"]
        : ["libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"];

    /// <summary>
    /// The path (or, from the loader's default search, the file name) hiprtc was loaded from, or null before the first hiprtc call or
    /// without hiprtc. The compile workers load the same file (<see cref="HiprtcWorkerPool"/>).
    /// </summary>
    public static string? RtcPath => s_rtcPath;

    private static nint Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath)
    {
        switch (name)
        {
            case Runtime:
                return LoadFirst(RuntimeNames, out _);
            case Rtc:
                nint handle = LoadFirst(RtcNames, out string? path);
                s_rtcPath = path;
                return handle;
            default:
                return 0;
        }
    }

    private static nint LoadFirst(string[] names, out string? loaded)
    {
        foreach (string? directory in Directories().Append(null))
        {
            foreach (string name in names)
            {
                string path = directory is null ? name : Path.Combine(directory, name);
                if ((directory is null || File.Exists(path)) && NativeLibrary.TryLoad(path, out nint handle))
                {
                    loaded = path;
                    return handle;
                }
            }
        }

        loaded = null;
        return 0;
    }

    /// <summary>The directories searched before the loader's default search.</summary>
    public static IEnumerable<string> Directories()
    {
        string? configured;
        lock (s_gate)
        {
            s_resolved = true;
            configured = s_runtimeDirectory;
        }

        configured ??= Environment.GetEnvironmentVariable("SHARPLIGHT_HIP_RUNTIME_DIR");
        if (!string.IsNullOrEmpty(configured))
        {
            yield return configured;
        }

        if (OperatingSystem.IsWindows())
        {
            if (Environment.GetEnvironmentVariable("HIP_PATH") is { Length: > 0 } hipPath)
            {
                yield return Path.Combine(hipPath, "bin");
            }

            yield break;
        }

        if (Environment.GetEnvironmentVariable("ROCM_PATH") is { Length: > 0 } rocmPath)
        {
            yield return Path.Combine(rocmPath, "lib");
        }

        yield return "/opt/rocm/lib";
    }
}
