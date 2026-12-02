using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Sharplight.Runtime;

/// <summary>
/// Finds model files whose bytes lie in many small pieces on the disk (#938). Such files read several times slower than the disk allows
/// whatever the reader: on the Mac mini a GGUF written while the disk was full was 581,235 extents of 8 KiB and read at 0.8 GB/s, a plain copy
/// of it 153 extents at 3.1 GB/s (docs/macos.md "Cold loads of large packages"). Users cannot see why such a model loads slowly, so model loads
/// look at their large files in the background and log <see cref="FileFragmentation.Describe"/> for a fragmented one.
/// </summary>
/// <remarks>
/// macOS only (<c>fcntl(F_LOG2PHYS_EXT)</c>, one call per extent); elsewhere <see cref="IsSupported"/> is false and nothing is measured. The scan
/// covers the first <see cref="DefaultScanBytes"/> of a file and stops after <see cref="DefaultBudget"/> (the 4.9 GB file above takes 0.45 s
/// in full, ~0.1 s for its first GiB), and the load's check runs on a thread-pool thread, off the load path. <c>SHARPLIGHT_FRAGMENTATION_CHECK=0</c>
/// turns the load's check off.
/// </remarks>
public static unsafe partial class ModelFileFragmentation
{
    /// <summary>The start of every warning line (<see cref="FileFragmentation.Describe"/>), for hosts that route warnings (Studio's log).</summary>
    public const string WarningPrefix = "Model file is fragmented";

    /// <summary>Bytes from the start of a file whose extents are counted by default.</summary>
    public const long DefaultScanBytes = 1L << 30;

    /// <summary>Files of a model folder looked at, the largest first.</summary>
    private const int MaxFiles = 16;

    private const int FLog2PhysExt = 65;

    /// <summary>Time a scan of one file may take by default; it then reports the bytes counted so far.</summary>
    public static TimeSpan DefaultBudget { get; } = TimeSpan.FromMilliseconds(250);

    /// <summary>Whether extents can be counted on this OS.</summary>
    public static bool IsSupported => OperatingSystem.IsMacOS();

    /// <summary>
    /// Counts the extents of the first <paramref name="maxBytes"/> of <paramref name="path"/>, or returns null where that is not supported or
    /// the file cannot be opened or queried (e.g. a network volume).
    /// </summary>
    /// <param name="path">The file.</param>
    /// <param name="maxBytes">Bytes from the file's start to look at.</param>
    /// <param name="budget">Time the scan may take (default <see cref="DefaultBudget"/>); then the bytes counted so far are reported.</param>
    public static FileFragmentation? Measure(string path, long maxBytes = DefaultScanBytes, TimeSpan? budget = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (!IsSupported)
        {
            return null;
        }

        SafeFileHandle file;
        try
        {
            file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }

        using (file)
        {
            long length = RandomAccess.GetLength(file);
            long limit = Math.Min(length, Math.Max(0, maxBytes));
            long stopAt = Stopwatch.GetTimestamp() + (long)((budget ?? DefaultBudget).TotalSeconds * Stopwatch.Frequency);
            int fd = (int)file.DangerousGetHandle();
            long offset = 0;
            long extents = 0;
            long lastEnd = -1;
            int calls = 0;
            while (offset < limit)
            {
                var query = new Log2Phys { ContigBytes = limit - offset, DevOffset = offset };
                if (Fcntl(fd, FLog2PhysExt, &query, &query, &query, &query, &query, &query, &query) < 0)
                {
                    if (extents == 0)
                    {
                        return null;
                    }

                    break;
                }

                if (query.ContigBytes <= 0)
                {
                    break;
                }

                if (query.DevOffset != lastEnd)
                {
                    extents++;
                }

                lastEnd = query.DevOffset + query.ContigBytes;
                offset += query.ContigBytes;
                if (++calls % 1024 == 0 && Stopwatch.GetTimestamp() > stopAt)
                {
                    break;
                }
            }

            return new FileFragmentation(path, length, Math.Min(offset, limit), extents);
        }
    }

    /// <summary>
    /// The fragmented files (<see cref="FileFragmentation.IsFragmented"/>) of a model: the file itself or the largest files of a model folder
    /// (two levels deep), and the auxiliary files. Empty where <see cref="IsSupported"/> is false.
    /// </summary>
    /// <param name="path">The model file or folder.</param>
    /// <param name="auxiliary">Auxiliary files or folders by role, or null.</param>
    public static IReadOnlyList<FileFragmentation> FindFragmented(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary = null)
    {
        if (!IsSupported)
        {
            return [];
        }

        var found = new List<FileFragmentation>();
        foreach (string file in LargeFiles([path, .. auxiliary?.Select(a => a.Value) ?? []]))
        {
            if (Measure(file) is { IsFragmented: true } result)
            {
                found.Add(result);
            }
        }

        return found;
    }

    /// <summary>
    /// Starts <see cref="FindFragmented"/> on a thread-pool thread and logs each fragmented file's warning; nothing where unsupported,
    /// without a log or with <c>SHARPLIGHT_FRAGMENTATION_CHECK=0</c>. Never throws.
    /// </summary>
    internal static void StartCheck(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary, Action<string>? log)
    {
        if (!IsSupported || log is null || string.IsNullOrEmpty(path)
            || FeatureToggles.Read("SHARPLIGHT_FRAGMENTATION_CHECK") is "0" or "off" or "false")
        {
            return;
        }

        var roles = auxiliary?.ToArray();
        _ = Task.Run(() =>
        {
            try
            {
                foreach (var result in FindFragmented(path, roles))
                {
                    log(result.Describe());
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                // A check that cannot look at the files says nothing.
            }
        });
    }

    /// <summary>Files of at least <see cref="FileFragmentation.MinFileBytes"/> among the paths (files, or folders searched two levels deep), largest first.</summary>
    private static List<string> LargeFiles(IEnumerable<string> paths)
    {
        var sizes = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (string path in paths)
        {
            if (string.IsNullOrEmpty(path))
            {
                continue;
            }

            if (Directory.Exists(path))
            {
                var options = new EnumerationOptions { RecurseSubdirectories = true, MaxRecursionDepth = 2, IgnoreInaccessible = true };
                foreach (string file in Directory.EnumerateFiles(path, "*", options))
                {
                    Add(sizes, file);
                }
            }
            else
            {
                Add(sizes, path);
            }
        }

        return [.. sizes.Where(s => s.Value >= FileFragmentation.MinFileBytes).OrderByDescending(s => s.Value).Take(MaxFiles).Select(s => s.Key)];
    }

    /// <summary>Adds the file behind <paramref name="path"/> (links followed: Hugging Face caches link into their blobs) with its length.</summary>
    private static void Add(Dictionary<string, long> sizes, string path)
    {
        try
        {
            FileSystemInfo info = new FileInfo(path);
            if (info.LinkTarget is not null)
            {
                info = info.ResolveLinkTarget(returnFinalTarget: true) ?? info;
            }

            if (info is FileInfo { Exists: true } file)
            {
                sizes.TryAdd(file.FullName, file.Length);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Unreadable entries are not looked at.
        }
    }

    // fcntl is variadic. Apple's arm64 convention passes variadic arguments on the stack, x86-64 in registers, so the pointer goes in as every
    // argument: the third argument register (x86-64) and, as the ninth integer argument, the first stack slot (arm64) both hold it.
    [LibraryImport("libc", EntryPoint = "fcntl", SetLastError = true)]
    private static partial int Fcntl(int fd, int command, Log2Phys* x2, Log2Phys* x3, Log2Phys* x4, Log2Phys* x5, Log2Phys* x6, Log2Phys* x7,
        Log2Phys* stack);

    /// <summary><c>struct log2phys</c> of sys/fcntl.h (<c>#pragma pack(4)</c>: 20 bytes).</summary>
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct Log2Phys
    {
        public uint Flags;
        public long ContigBytes;
        public long DevOffset;
    }
}
