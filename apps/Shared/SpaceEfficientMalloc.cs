using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Sharplight.Launch;

/// <summary>
/// Starts Sharplight's own long-lived processes on macOS with <c>MallocSpaceEfficient=1</c> (#902). macOS's allocator (xzone malloc)
/// keeps freed memory in the process footprint until the system runs short of memory, and only the environment at process start
/// changes that (docs/c-api.md, "Native heap (macOS, #809)"). After a load that compiles Metal kernels that is 400-500 MiB of freed
/// Slang and compiler memory, loaded and after the unload. When neither <c>MallocSpaceEfficient</c> nor <c>MallocLargeCache</c> is set,
/// <see cref="Relaunch"/> sets the variable and replaces the process with itself (<c>execv</c>: same process id, arguments, open files).
/// Setting either variable to any value, <c>MallocSpaceEfficient=0</c> included, keeps the process as it was started.
/// </summary>
/// <remarks>
/// Linked into Sharplight Studio and the <c>sharplight</c> CLI (apps/Shared). The app bundle sets the variable already through
/// <c>LSEnvironment</c> (packaging/macos/Info.plist) when LaunchServices starts it, so the relaunch only happens when the executable is run
/// directly. The C API library cannot do this for its host (docs/c-api.md).
/// </remarks>
internal static partial class SpaceEfficientMalloc
{
    /// <summary>The libmalloc variable the relaunch sets.</summary>
    public const string Variable = "MallocSpaceEfficient";

    /// <summary>The other libmalloc variable that makes freed memory go back (#809); when it is set, the process is left alone.</summary>
    public const string LargeCacheVariable = "MallocLargeCache";

    /// <summary>
    /// On macOS, when the process environment chose no malloc policy (<see cref="ShouldRelaunch"/>) and no debugger is attached, sets
    /// <see cref="Variable"/> to 1 and replaces the process with its executable and its original arguments. Returns (false) when it
    /// didn't or <c>execv</c> failed; never returns on success.
    /// </summary>
    public static bool Relaunch()
    {
        if (!OperatingSystem.IsMacOS() || Debugger.IsAttached || !ShouldRelaunch(Environment.GetEnvironmentVariable))
        {
            return false;
        }

        var path = Environment.ProcessPath;
        if (string.IsNullOrEmpty(path))
        {
            return false;
        }

        Exec(path);
        return false;
    }

    /// <summary>Whether the environment leaves the malloc policy open: neither <see cref="Variable"/> nor <see cref="LargeCacheVariable"/> is set.</summary>
    /// <param name="variable">Reads an environment variable.</param>
    internal static bool ShouldRelaunch(Func<string, string?> variable) => variable(Variable) is null && variable(LargeCacheVariable) is null;

    /// <summary>
    /// Sets the variable in the native environment (the one <c>execv</c> passes on; <see cref="Environment.SetEnvironmentVariable(string, string)"/>
    /// only changes .NET's copy) and runs <paramref name="path"/> with the process's original <c>argv</c>, which also carries the
    /// <c>dotnet</c> host's own arguments when the app runs as <c>dotnet app.dll</c>.
    /// </summary>
    private static unsafe void Exec(string path)
    {
        var argv = *GetArgv();
        if (argv is null || SetEnv(Variable, "1", 1) != 0)
        {
            return;
        }

        var file = Marshal.StringToCoTaskMemUTF8(path);
        try
        {
            ExecV(file, argv);
            Console.Error.WriteLine($"Could not restart with {Variable}=1 (errno {Marshal.GetLastSystemError()}); macOS keeps freed memory in the footprint.");
        }
        finally
        {
            Marshal.FreeCoTaskMem(file);
        }
    }

    [LibraryImport("libSystem.dylib", EntryPoint = "_NSGetArgv")]
    private static unsafe partial byte*** GetArgv();

    [LibraryImport("libSystem.dylib", EntryPoint = "setenv", StringMarshalling = StringMarshalling.Utf8)]
    private static partial int SetEnv(string name, string value, int overwrite);

    [LibraryImport("libSystem.dylib", EntryPoint = "execv", SetLastError = true)]
    private static unsafe partial int ExecV(IntPtr path, byte** argv);
}
