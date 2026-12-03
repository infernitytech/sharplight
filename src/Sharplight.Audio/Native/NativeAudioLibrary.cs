using System.Reflection;
using System.Runtime.InteropServices;

namespace Sharplight.Audio.Native;

/// <summary>
/// Locates and loads the native library: the application's normal probing (NuGet <c>runtimes/&lt;rid&gt;/native</c> assets), then the
/// <c>runtimes/&lt;rid&gt;/native</c> folder next to the assembly (development builds). An explicit path goes first:
/// <see cref="NativeAudioDeviceOptions.LibraryPath"/>, else the <c>SHARPLIGHT_AUDIO_LIBRARY</c> path.
/// </summary>
public static class NativeAudioLibrary
{
    /// <summary>Environment variable holding an explicit path to the native library (fallback of <see cref="NativeAudioDeviceOptions.LibraryPath"/>); it takes precedence over probing.</summary>
    public const string PathVariable = "SHARPLIGHT_AUDIO_LIBRARY";

    private static readonly Lazy<string?> s_loadError = new(Probe);
    private static int s_resolverInstalled;
    private static readonly Lock s_lock = new();
    private static string? s_configured;
    private static bool s_resolved;

    /// <summary>
    /// Sets the path of <see cref="NativeAudioDeviceOptions.LibraryPath"/>. Null leaves the configuration as it is. Before the library is
    /// loaded the last path wins; afterwards only the one in effect may be set again.
    /// </summary>
    /// <param name="path">The library path, or null.</param>
    /// <exception cref="InvalidOperationException">The library was already loaded and <paramref name="path"/> differs.</exception>
    internal static void Configure(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return;
        }

        lock (s_lock)
        {
            if (s_resolved && !string.Equals(s_configured, path, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"NativeAudioDeviceOptions.LibraryPath '{path}' comes too late: the native audio library was already loaded ({s_configured ?? "the default"}) and stays for the process.");
            }

            s_configured = path;
        }
    }

    /// <summary>Whether the native library for this platform was found and matches the expected ABI version.</summary>
    public static bool IsAvailable => s_loadError.Value is null;

    /// <summary>Why <see cref="IsAvailable"/> is false; <see langword="null"/> when the library loaded.</summary>
    public static string? UnavailableReason => s_loadError.Value;

    /// <summary>Versions of the library and the bundled codecs, for example <c>miniaudio 0.11.26; libopus 1.6.1</c>; empty when unavailable.</summary>
    public static string VersionText => IsAvailable ? Marshal.PtrToStringUTF8(NativeMethods.sla_version_string()) ?? string.Empty : string.Empty;

    /// <summary>Installs the import resolver; idempotent.</summary>
    internal static void EnsureResolver()
    {
        if (Interlocked.Exchange(ref s_resolverInstalled, 1) == 0)
        {
            NativeLibrary.SetDllImportResolver(typeof(NativeAudioLibrary).Assembly, Resolve);
        }
    }

    /// <summary>Throws <see cref="PlatformNotSupportedException"/> when the library is unavailable.</summary>
    internal static void ThrowIfUnavailable()
    {
        string? error = s_loadError.Value;
        if (error is not null)
        {
            throw new PlatformNotSupportedException(error);
        }
    }

    private static string? Probe()
    {
        EnsureResolver();
        try
        {
            int abi = NativeMethods.sla_abi_version();
            return abi == NativeMethods.AbiVersion ? null : $"The native audio library has ABI version {abi}, expected {NativeMethods.AbiVersion}.";
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            return $"The native audio library for {RuntimeIdentifier} could not be loaded: {exception.Message}";
        }
    }

    private static string RuntimeIdentifier
    {
        get
        {
            string os = OperatingSystem.IsWindows() ? "win" : OperatingSystem.IsMacOS() ? "osx" : "linux";
            string architecture = RuntimeInformation.ProcessArchitecture switch
            {
                Architecture.Arm64 => "arm64",
                Architecture.X64 => "x64",
                var other => other.ToString().ToLowerInvariant(),
            };
            return $"{os}-{architecture}";
        }
    }

    private static string FileName => OperatingSystem.IsWindows() ? "sharplight_audio.dll" : OperatingSystem.IsMacOS() ? "libsharplight_audio.dylib" : "libsharplight_audio.so";

    private static nint Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != NativeMethods.Library)
        {
            return 0;
        }

        string? explicitPath;
        lock (s_lock)
        {
            s_resolved = true;
            explicitPath = s_configured;
        }

        explicitPath ??= Environment.GetEnvironmentVariable(PathVariable);
        if (!string.IsNullOrEmpty(explicitPath) && NativeLibrary.TryLoad(explicitPath, out nint explicitHandle))
        {
            return explicitHandle;
        }

        if (NativeLibrary.TryLoad(libraryName, assembly, searchPath, out nint handle))
        {
            return handle;
        }

        string candidate = Path.Combine(AppContext.BaseDirectory, "runtimes", RuntimeIdentifier, "native", FileName);
        return File.Exists(candidate) && NativeLibrary.TryLoad(candidate, out handle) ? handle : 0;
    }
}
