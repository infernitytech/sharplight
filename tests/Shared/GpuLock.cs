using System.Diagnostics;
using System.Globalization;

namespace Sharplight.Testing;

/// <summary>
/// The machine-wide GPU lock of macOS test runs (#1898): every test suite compiles this file in (Directory.Build.targets). The Mac mini has one
/// GPU for all agent slots. Its runner reserves it only for sessions whose issue requires a GPU, and Metal shows every slot the GPU anyway. A
/// suite running GPU work in another slot then slows a benchmark's small dependent launches 4-6x (#1861). So on macOS every test process that
/// opens a GPU device (Metal, or Vulkan through MoltenVK) first takes an exclusive <c>flock</c> on <c>$SHARPLIGHT_SCRATCH/metal-gpu.lock</c>. It
/// waits for the lock, then holds it until it exits. <c>tools/gpu_lock.py</c> takes the same lock for other commands (bench tools, scripts),
/// and <c>tools/affected-tests.py --run</c> takes it for its GPU runs.
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item><c>SHARPLIGHT_GPU_LOCK=held</c>: a parent process (<c>tools/gpu_lock.py</c>, <c>affected-tests.py</c>) holds the lock for this one,
/// which must not wait for it (a lock is per open file, so the child would wait for its parent forever).</item>
/// <item><c>SHARPLIGHT_GPU_LOCK=0</c>: no lock (a machine where nothing else uses the GPU).</item>
/// </list>
/// The lock is released by the OS when the process exits, also after a crash or a kill, so no stale lock is left. The holder's pid and command
/// are written to <c>metal-gpu.lock.holder</c> beside it for the waiting message. Elsewhere than on macOS the runner assigns GPUs per session
/// (<c>CUDA_VISIBLE_DEVICES</c>, <c>SHARPLIGHT_VK_DEVICES</c>) and nothing is locked.
/// </remarks>
internal static class GpuLock
{
    /// <summary>The environment variable that skips (<c>held</c>, <c>0</c>) the lock.</summary>
    public const string Variable = "SHARPLIGHT_GPU_LOCK";

    private static readonly Lock Gate = new();
    private static FileStream? _held;
    private static bool _done;

    /// <summary>The lock file (<c>$SHARPLIGHT_SCRATCH/metal-gpu.lock</c>).</summary>
    public static string Path { get; } = System.IO.Path.Combine(TestScratch.ResolveRoot(), "metal-gpu.lock");

    /// <summary>True when this process holds the lock itself (not through a parent).</summary>
    public static bool Held => _held is not null;

    /// <summary>
    /// Takes the lock on macOS unless a parent holds it or it is switched off, waiting as long as another process holds it; the lock stays
    /// held until the process exits. Later calls return at once.
    /// </summary>
    public static void Acquire()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        lock (Gate)
        {
            if (_done)
            {
                return;
            }

            _done = true;
            string? mode = Environment.GetEnvironmentVariable(Variable);
            if (mode is "held" or "0")
            {
                return;
            }

            _held = Wait();
            if (_held is not null)
            {
                // Child processes (they inherit the environment) must not wait for the lock their parent holds.
                Environment.SetEnvironmentVariable(Variable, "held");
            }
        }
    }

    private static FileStream? Wait()
    {
        var started = Stopwatch.StartNew();
        var nextNote = TimeSpan.Zero;
        while (true)
        {
            try
            {
                System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(Path)!);

                // FileShare.None is an exclusive, non-blocking flock on Unix: the same lock as tools/gpu_lock.py's fcntl.flock.
                var stream = new FileStream(Path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
                WriteHolder();
                if (started.Elapsed > TimeSpan.FromSeconds(1))
                {
                    Console.Error.WriteLine($"GpuLock: got the GPU lock after {started.Elapsed.TotalMinutes:0.0} min");
                }

                return stream;
            }
            catch (IOException) when (started.Elapsed < TimeSpan.FromHours(12))
            {
                if (started.Elapsed >= nextNote)
                {
                    Console.Error.WriteLine($"GpuLock: waiting for the machine's GPU lock ({Path}, #1898), held by {Holder()}");
                    nextNote += TimeSpan.FromMinutes(5);
                }

                Thread.Sleep(1000);
            }
            catch (Exception e) when (e is UnauthorizedAccessException or IOException)
            {
                // Unwritable scratch root or 12 h of waiting: run unlocked rather than not at all.
                Console.Error.WriteLine($"GpuLock: running without the GPU lock ({e.Message})");
                return null;
            }
        }
    }

    private static string HolderPath => Path + ".holder";

    private static void WriteHolder()
    {
        try
        {
            string command = string.Join(' ', Environment.GetCommandLineArgs().Take(4));
            File.WriteAllText(HolderPath, $"pid {Environment.ProcessId} since {DateTime.Now.ToString("HH:mm:ss", CultureInfo.InvariantCulture)}: {command}\n");
        }
        catch (Exception e) when (e is UnauthorizedAccessException or IOException)
        {
            // Only the waiting message reads it.
        }
    }

    private static string Holder()
    {
        try
        {
            return File.ReadAllText(HolderPath).Trim();
        }
        catch (Exception e) when (e is UnauthorizedAccessException or IOException)
        {
            return "another process";
        }
    }
}
