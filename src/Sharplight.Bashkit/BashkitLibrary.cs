using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Bashkit.Interop;

namespace Sharplight.Bashkit;

/// <summary>
/// The native bashkit library of this process: where it is loaded from and what it reports about itself. The Sharplight.Bashkit
/// package carries it for win-x64, linux-x64, linux-arm64 (glibc 2.35 or newer), osx-x64 and osx-arm64; other platforms need a library
/// built from bashkit's sources and <see cref="Path"/>.
/// </summary>
public static class BashkitLibrary
{
    private static readonly Lock s_gate = new();
    private static string? s_path;
    private static bool s_loaded;

    /// <summary>
    /// The file to load (<c>libbashkit.so</c>, <c>libbashkit.dylib</c>, <c>bashkit.dll</c>), set before the first shell is created;
    /// afterwards a different value throws. Without it the library comes from the <c>BASHKIT_LIBRARY</c> environment variable, then
    /// from <c>runtimes/&lt;rid&gt;/native/</c> next to the application, then from the platform's library search.
    /// </summary>
    public static string? Path
    {
        get
        {
            lock (s_gate)
            {
                return s_path;
            }
        }

        set
        {
            lock (s_gate)
            {
                if (s_loaded && value != s_path)
                {
                    throw new InvalidOperationException("The bashkit library is already loaded; set BashkitLibrary.Path before the first use.");
                }

                s_path = value;
            }
        }
    }

    /// <summary>The bashkit version of the loaded library (e.g. <c>0.23.0</c>).</summary>
    public static string Version => Encoding.UTF8.GetString(BashkitNative.Version().AsSpan());

    /// <summary>What the loaded library was compiled with, as bashkit's JSON (<c>{"abi":1,"features":["jq","python",...]}</c>).</summary>
    public static string CapabilitiesJson => Encoding.UTF8.GetString(BashkitNative.CapabilitiesJson().AsSpan());

    /// <summary>The import resolver of the binding's P/Invokes.</summary>
    internal static IntPtr Load(Assembly assembly, DllImportSearchPath? searchPath)
    {
        string? path;
        lock (s_gate)
        {
            s_loaded = true;
            path = s_path;
        }

        if (path is { Length: > 0 })
        {
            return NativeLibrary.Load(path);
        }

        if (Environment.GetEnvironmentVariable("BASHKIT_LIBRARY") is { Length: > 0 } fromEnvironment)
        {
            return NativeLibrary.Load(fromEnvironment);
        }

        string file = OperatingSystem.IsWindows() ? "bashkit.dll" : OperatingSystem.IsMacOS() ? "libbashkit.dylib" : "libbashkit.so";
        string os = OperatingSystem.IsWindows() ? "win" : OperatingSystem.IsMacOS() ? "osx" : "linux";
        string rid = $"{os}-{RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant()}";
        foreach (string candidate in new[] { rid, RuntimeInformation.RuntimeIdentifier })
        {
            string local = System.IO.Path.Combine(AppContext.BaseDirectory, "runtimes", candidate, "native", file);
            if (File.Exists(local))
            {
                return NativeLibrary.Load(local);
            }
        }

        return NativeLibrary.TryLoad(BashkitNative.Library, assembly, searchPath, out var handle) ? handle : IntPtr.Zero;
    }
}
