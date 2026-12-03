using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Sharplight.Testing;

/// <summary>
/// Scratch space of the test processes (#1049, CLAUDE.md "Scratch space"): every test suite compiles this file in (Directory.Build.targets).
/// Before any test runs, the process's temp folder (<c>TMPDIR</c> / <c>TMP</c> / <c>TEMP</c>, so <see cref="Path.GetTempPath"/>,
/// <see cref="Directory.CreateTempSubdirectory(string?)"/> and child processes) becomes a folder of its own below
/// <c>$SHARPLIGHT_SCRATCH/tests/&lt;pid&gt;</c>, which is deleted when the process exits — whatever the tests left there, also after
/// failures. The folders of test processes that died without exiting (a crash, a kill) are deleted by the next test process.
/// </summary>
/// <remarks>
/// <c>SHARPLIGHT_SCRATCH</c> is the machine's scratch root (default <c>/tmp/sharplight</c> on Linux and macOS, <c>%TEMP%\sharplight</c> on
/// Windows; <c>SHARPLIGHT_WORK</c>, its earlier name, is still read). Point it at a disk-backed volume where <c>/tmp</c> is a small tmpfs.
/// <c>SHARPLIGHT_TEST_KEEP_TEMP=1</c> keeps the folder for a look at the outputs. Folders of more than
/// <c>SHARPLIGHT_TEST_TEMP_REPORT_MB</c> (default 256) at exit are reported on stderr with their largest entries: those tests should
/// clean up after themselves, since the folder only goes away at the end of the run.
/// </remarks>
internal static class TestScratch
{
    /// <summary>The environment variable naming the machine's scratch root.</summary>
    public const string RootVariable = "SHARPLIGHT_SCRATCH";

    private const string ProcessFolders = "tests";
    private static readonly object Gate = new();
    private static string? _directory;

    /// <summary>The machine's scratch root (see the remarks of <see cref="TestScratch"/>).</summary>
    public static string Root { get; } = ResolveRoot();

    /// <summary>This process's temp folder, deleted at exit.</summary>
    public static string Directory => _directory ?? Initialize();

    /// <summary>Redirects the temp folder before the first test runs.</summary>
#pragma warning disable CA2255 // Test executables: the module initializer is the earliest hook before any test code.
    [ModuleInitializer]
    internal static void OnLoad() => Initialize();
#pragma warning restore CA2255

    /// <summary>The scratch root from the environment, or the platform default.</summary>
    public static string ResolveRoot()
    {
        string? configured = Environment.GetEnvironmentVariable(RootVariable);
        if (string.IsNullOrWhiteSpace(configured))
        {
            configured = Environment.GetEnvironmentVariable("SHARPLIGHT_WORK");
        }

        if (!string.IsNullOrWhiteSpace(configured))
        {
            return Path.GetFullPath(configured);
        }

        // Not $TMPDIR on Unix: macOS's per-user folder is long enough that Unix socket paths below it (.NET's diagnostics socket of child processes) overflow.
        return OperatingSystem.IsWindows() ? Path.Combine(Path.GetTempPath(), "sharplight") : "/tmp/sharplight";
    }

    private static string Initialize()
    {
        lock (Gate)
        {
            if (_directory is not null)
            {
                return _directory;
            }

            string processes = Path.Combine(Root, ProcessFolders);
            string own = Path.Combine(processes, Environment.ProcessId.ToString(System.Globalization.CultureInfo.InvariantCulture));
            try
            {
                System.IO.Directory.CreateDirectory(own);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // An unusable scratch root leaves the temp folder alone rather than failing every test.
                Console.Error.WriteLine($"TestScratch: cannot create {own} ({e.Message}); the temp folder stays {Path.GetTempPath()}");
                return _directory = Path.GetTempPath();
            }

            // Another test assembly of the same process may have redirected already: the folder is per process.
            foreach (string variable in (string[])["TMPDIR", "TMP", "TEMP"])
            {
                Environment.SetEnvironmentVariable(variable, own + Path.DirectorySeparatorChar);
            }

            _directory = own;
            AppDomain.CurrentDomain.ProcessExit += (_, _) => Cleanup(own);
            ThreadPool.QueueUserWorkItem(_ => DeleteDeadProcessFolders(processes));
            return own;
        }
    }

    private static void Cleanup(string directory)
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_KEEP_TEMP") == "1")
        {
            Console.Error.WriteLine($"TestScratch: kept {directory} (SHARPLIGHT_TEST_KEEP_TEMP=1)");
            return;
        }

        try
        {
            Report(directory);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The report is a hint; the deletion below is what matters.
        }

        TryDelete(directory);
    }

    /// <summary>Names the largest leftovers when the folder holds more than the report threshold.</summary>
    private static void Report(string directory)
    {
        long limit = long.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_TEMP_REPORT_MB"), out long mb) ? mb : 256;
        var entries = new DirectoryInfo(directory).EnumerateFileSystemInfos().Select(e => (Name: e.Name, Bytes: Size(e))).ToList();
        long total = entries.Sum(e => e.Bytes);
        if (total <= limit << 20)
        {
            return;
        }

        string largest = string.Join(", ", entries.OrderByDescending(e => e.Bytes).Take(5).Select(e => $"{e.Name} {e.Bytes >> 20} MB"));
        Console.Error.WriteLine(
            $"TestScratch: {Path.GetFileName(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar))} left {total >> 20} MB in its temp folder " +
            $"(largest: {largest}); deleting it now, but those tests should delete their outputs when done (#1049)");
    }

    private static long Size(FileSystemInfo entry) => entry switch
    {
        FileInfo file => file.Length,
        DirectoryInfo directory when !directory.Attributes.HasFlag(FileAttributes.ReparsePoint) =>
            directory.EnumerateFiles("*", new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true }).Sum(f => f.Length),
        _ => 0,
    };

    /// <summary>Deletes the folders of test processes that are gone (crashed or killed before their exit cleanup).</summary>
    private static void DeleteDeadProcessFolders(string processes)
    {
        try
        {
            foreach (string folder in System.IO.Directory.EnumerateDirectories(processes))
            {
                if (int.TryParse(Path.GetFileName(folder), out int pid) && pid != Environment.ProcessId && !IsRunning(pid))
                {
                    TryDelete(folder);
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Best effort: tools/clean-scratch.sh catches whatever is left.
        }
    }

    private static bool IsRunning(int pid)
    {
        try
        {
            using var process = Process.GetProcessById(pid);
            return !process.HasExited;
        }
        catch (ArgumentException)
        {
            return false;
        }
        catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            // Unknown: keep the folder.
            return true;
        }
    }

    private static void TryDelete(string directory)
    {
        try
        {
            System.IO.Directory.Delete(directory, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // A file still open (Windows) or not ours; the next run or tools/clean-scratch.sh retries.
        }
    }
}
