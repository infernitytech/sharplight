using System.Reflection;
using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>
/// Locates the native WebGPU library (wgpu-native or Dawn) for the <see cref="LibraryImportAttribute"/> declarations of
/// <see cref="WgpuApi"/>. Searched in order: the path given to <see cref="Configure"/>, the environment variable
/// <c>SHARPLIGHT_WEBGPU_LIBRARY</c> (a file, or a directory holding one of the default names), then the default names
/// (<c>libwgpu_native</c> / <c>libwebgpu_dawn</c> with the platform's extension) beside the application (where the
/// <c>Sharplight.WebGpu.Runtime</c> package puts wgpu-native), under its <c>runtimes/&lt;rid&gt;/native/</c> and through the loader's
/// default search. Configured once per process: the library stays loaded. In browser WebAssembly (#2130) the imports are linked statically
/// into <c>dotnet.native.wasm</c> (emdawnwebgpu, src/Sharplight.WebGpu/browser): nothing is loaded there and no export is probed.
/// </summary>
internal static class WebGpuLibrary
{
    /// <summary>Library name of the imports.</summary>
    public const string Name = "sharplight-webgpu";

    private const string EnvironmentVariable = "SHARPLIGHT_WEBGPU_LIBRARY";

    private static readonly Lock s_gate = new();
    private static bool s_registered;
    private static bool s_resolved;
    private static string? s_path;
    private static nint s_handle;

    /// <summary>Sets the library file (or directory) tried first; throws when the library was already searched with another one.</summary>
    /// <param name="path">The path, or null to keep the default search.</param>
    /// <exception cref="InvalidOperationException">The library was already searched with another path.</exception>
    public static void Configure(string? path)
    {
        lock (s_gate)
        {
            if (string.IsNullOrWhiteSpace(path))
            {
                return;
            }

            if (s_resolved && !string.Equals(path, s_path, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"The WebGPU library path '{path}' comes too late: the library was already searched ({s_path ?? "the default locations"}) and stays for the process.");
            }

            s_path = path;
        }
    }

    /// <summary>Registers the resolver of the imports; idempotent.</summary>
    public static void EnsureResolver()
    {
        lock (s_gate)
        {
            if (s_registered || OperatingSystem.IsBrowser())
            {
                return;
            }

            NativeLibrary.SetDllImportResolver(typeof(WebGpuLibrary).Assembly, Resolve);
            s_registered = true;
        }
    }

    private static string[] DefaultNames
    {
        get
        {
            if (OperatingSystem.IsWindows())
            {
                return ["wgpu_native.dll", "webgpu_dawn.dll"];
            }

            if (OperatingSystem.IsMacOS())
            {
                return ["libwgpu_native.dylib", "libwebgpu_dawn.dylib"];
            }

            return ["libwgpu_native.so", "libwebgpu_dawn.so"];
        }
    }

    /// <summary>The runtime identifier Sharplight.WebGpu.Runtime packs the library under (linux-x64, linux-arm64, win-x64, osx-arm64).</summary>
    private static string PackageRuntimeIdentifier
    {
        get
        {
            string os = OperatingSystem.IsWindows() ? "win" : OperatingSystem.IsMacOS() ? "osx" : "linux";
            string arch = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "arm64" : "x64";
            return $"{os}-{arch}";
        }
    }

    /// <summary>Whether the loaded library exports a function; false when the library cannot be loaded.</summary>
    /// <param name="function">The exported name, e.g. the wgpu-native extension <c>wgpuDevicePoll</c>.</param>
    public static bool HasExport(string function)
    {
        if (OperatingSystem.IsBrowser())
        {
            return false;
        }

        nint handle = Load();
        return handle != 0 && NativeLibrary.TryGetExport(handle, function, out _);
    }

    private static nint Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath)
    {
        return name == Name ? Load() : 0;
    }

    private static nint Load()
    {
        lock (s_gate)
        {
            if (s_handle != 0)
            {
                return s_handle;
            }

            s_resolved = true;
            foreach (string candidate in Candidates(s_path))
            {
                if (NativeLibrary.TryLoad(candidate, out nint handle))
                {
                    s_handle = handle;
                    return handle;
                }
            }

            return 0;
        }
    }

    private static IEnumerable<string> Candidates(string? configured)
    {
        string? fromEnvironment = Sharplight.Runtime.FeatureToggles.Read(EnvironmentVariable);
        foreach (string? location in new[] { configured, fromEnvironment })
        {
            if (string.IsNullOrWhiteSpace(location))
            {
                continue;
            }

            if (Directory.Exists(location))
            {
                foreach (string defaultName in DefaultNames)
                {
                    yield return Path.Combine(location, defaultName);
                }
            }
            else
            {
                yield return location;
            }
        }

        foreach (string defaultName in DefaultNames)
        {
            yield return Path.Combine(AppContext.BaseDirectory, defaultName);
        }

        // Sharplight.WebGpu.Runtime (#2185) in an application built without a runtime identifier: its native assets stay under
        // runtimes/<rid>/native/ of the output.
        foreach (string defaultName in DefaultNames)
        {
            yield return Path.Combine(AppContext.BaseDirectory, "runtimes", PackageRuntimeIdentifier, "native", defaultName);
        }

        foreach (string defaultName in DefaultNames)
        {
            yield return defaultName;
        }
    }
}
