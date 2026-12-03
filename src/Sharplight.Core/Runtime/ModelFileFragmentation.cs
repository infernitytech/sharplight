using System.Collections.Concurrent;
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
/// macOS (<c>fcntl(F_LOG2PHYS_EXT)</c>, one call per extent) and Linux (<c>ioctl(FS_IOC_FIEMAP)</c>, #947); elsewhere <see cref="IsSupported"/>
/// is false and nothing is measured. The scan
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

    /// <summary><c>FS_IOC_FIEMAP</c> = <c>_IOWR('f', 11, struct fiemap)</c> (32-byte struct, generic encoding).</summary>
    private const nuint FsIocFiemap = 0xC020660B;

    /// <summary>Extents asked for per FIEMAP call.</summary>
    private const int FiemapBatch = 512;

    /// <summary><c>FIEMAP_FLAG_SYNC</c>: the kernel writes the range's dirty pages back first, so freshly written data has its place (#1128).</summary>
    private const uint FiemapFlagSync = 0x1;

    private const uint FiemapExtentLast = 0x1;
    private const uint FiemapExtentUnknown = 0x2;
    private const uint FiemapExtentDelalloc = 0x4;
    private const uint FiemapExtentEncoded = 0x8;
    private const uint FiemapExtentDataInline = 0x200;
    private const uint FiemapExtentDataTail = 0x400;

    /// <summary>Time a scan of one file may take by default; it then reports the bytes counted so far.</summary>
    public static TimeSpan DefaultBudget { get; } = TimeSpan.FromMilliseconds(250);

    /// <summary>
    /// Whether extents can be counted on this OS: macOS, and Linux kernels (Android too) on architectures with the generic ioctl number
    /// encoding.
    /// </summary>
    public static bool IsSupported { get; } = OperatingSystem.IsMacOS()
        || ((OperatingSystem.IsLinux() || OperatingSystem.IsAndroid())
            && RuntimeInformation.OSArchitecture is Architecture.X64 or Architecture.Arm64 or Architecture.X86 or Architecture.Arm
                or Architecture.RiscV64 or Architecture.LoongArch64);

    /// <summary>
    /// Counts the extents of the first <paramref name="maxBytes"/> of <paramref name="path"/>, or returns null where that is not supported,
    /// the file cannot be opened or queried (e.g. a network volume or tmpfs) or its layout says nothing (Linux: a mostly compressed file).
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
            var result = OperatingSystem.IsMacOS() ? MeasureMac(path, fd, length, limit, stopAt) : MeasureLinux(path, fd, length, limit, stopAt);
            return result is null ? null : WithVolume(result);
        }
    }

    /// <summary>Adds the free and total bytes of the file's volume (statfs), where they can be read.</summary>
    private static FileFragmentation WithVolume(FileFragmentation result)
    {
        try
        {
            string? folder = Path.GetDirectoryName(Path.GetFullPath(result.Path));
            if (string.IsNullOrEmpty(folder))
            {
                return result;
            }

            var drive = new DriveInfo(folder);
            return result with { VolumeFreeBytes = drive.AvailableFreeSpace, VolumeTotalBytes = drive.TotalSize };
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return result;
        }
    }

    /// <summary>macOS: <c>fcntl(F_LOG2PHYS_EXT)</c>, one call per extent.</summary>
    private static FileFragmentation? MeasureMac(string path, int fd, long length, long limit, long stopAt)
    {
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

    /// <summary>
    /// Linux: <c>ioctl(FS_IOC_FIEMAP)</c>, <see cref="FiemapBatch"/> extents per call. Extents whose place on the disk says nothing about the
    /// read speed are left out of the scanned bytes and the count: not yet written ones (<c>UNKNOWN</c> / <c>DELALLOC</c>, no place yet),
    /// compressed ones (<c>ENCODED</c>: btrfs with <c>compress=</c> stores 128 KiB per extent) and data stored in metadata
    /// (<c>DATA_INLINE</c> / <c>DATA_TAIL</c>). Holes are not counted either. The calls pass <c>FIEMAP_FLAG_SYNC</c> (#1128): without it a file
    /// still in the page cache (just written, a download that finished seconds ago) is one <c>DELALLOC</c> extent on btrfs and ext4, i.e. no
    /// extents at all; with it the kernel writes the scanned range back first (a no-op for files already on the disk). A filesystem that
    /// rejects the flag is asked again without it. A file whose looked-at bytes are at least 1/8 compressed gives
    /// null: the uncompressed stretches between compressed extents are small pieces whatever the disk's state (a bf16 safetensors shard on
    /// Fedora's default btrfs: 269 pieces of 807 KiB on average), and a copy is compressed the same way. Filesystems without FIEMAP (tmpfs,
    /// most network filesystems) give null too.
    /// </summary>
    private static FileFragmentation? MeasureLinux(string path, int fd, long length, long limit, long stopAt)
    {
        const uint skipped = FiemapExtentUnknown | FiemapExtentDelalloc | FiemapExtentDataInline | FiemapExtentDataTail;
        int size = sizeof(Fiemap) + FiemapBatch * sizeof(FiemapExtent);
        var map = (Fiemap*)NativeMemory.AllocZeroed((nuint)size);
        try
        {
            var found = (FiemapExtent*)(map + 1);
            long offset = 0;
            long scanned = 0;
            long compressed = 0;
            long extents = 0;
            long lastEnd = -1;
            bool first = true;
            uint flags = FiemapFlagSync;
            while (offset < limit)
            {
                *map = new Fiemap { Start = (ulong)offset, Length = (ulong)(limit - offset), Flags = flags, ExtentCount = FiemapBatch };
                if (Ioctl(fd, FsIocFiemap, map) < 0)
                {
                    if (first && flags != 0)
                    {
                        flags = 0;
                        continue;
                    }

                    if (first)
                    {
                        return null;
                    }

                    break;
                }

                first = false;
                uint mapped = Math.Min(map->MappedExtents, FiemapBatch);
                bool last = mapped < FiemapBatch;
                long before = offset;
                for (int i = 0; i < mapped; i++)
                {
                    ref readonly FiemapExtent e = ref found[i];
                    long logical = (long)e.Logical;
                    long end = Math.Min(logical + (long)e.Length, limit);
                    last |= (e.Flags & FiemapExtentLast) != 0;
                    long start = Math.Max(logical, offset);
                    if (end <= start)
                    {
                        continue;
                    }

                    offset = end;
                    if ((e.Flags & FiemapExtentEncoded) != 0)
                    {
                        compressed += end - start;
                        lastEnd = -1;
                        continue;
                    }

                    if ((e.Flags & skipped) != 0)
                    {
                        lastEnd = -1;
                        continue;
                    }

                    long physical = (long)e.Physical + (start - logical);
                    if (physical != lastEnd)
                    {
                        extents++;
                    }

                    lastEnd = physical + (end - start);
                    scanned += end - start;
                }

                if (last || offset == before || Stopwatch.GetTimestamp() > stopAt)
                {
                    break;
                }
            }

            // Mostly compressed: the uncompressed stretches between compressed extents are small pieces whatever the disk's state, and a
            // copy is compressed the same way, so there is nothing to judge.
            if (compressed > 0 && compressed * 8 >= compressed + scanned)
            {
                return null;
            }

            return new FileFragmentation(path, length, scanned, extents);
        }
        finally
        {
            NativeMemory.Free(map);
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
    /// Fragmented files already warned about in this process, by path, with the length and write time they had then (#1053): a long-running
    /// host or Studio warns once per file, and again only after the file was rewritten.
    /// </summary>
    private static readonly ConcurrentDictionary<string, (long Length, DateTime Written)> Warned = new(StringComparer.Ordinal);

    /// <summary>
    /// Starts <see cref="FindFragmented"/> on a thread-pool thread and logs each fragmented file's warning, once per file and process (until
    /// the file changes); nothing where unsupported, without a log or with <c>SHARPLIGHT_FRAGMENTATION_CHECK=0</c>
    /// (loads skip the call when <see cref="Tasks.TaskLoadOptions.FragmentationCheck"/> is off and the toggle does not force it on). Never throws.
    /// </summary>
    internal static void StartCheck(string path, IEnumerable<KeyValuePair<string, string>>? auxiliary, Action<string>? log)
    {
        if (!IsSupported || log is null || string.IsNullOrEmpty(path)
            || ProcessOverrides.FragmentationCheck == false)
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
                    var stamp = (result.FileBytes, File.GetLastWriteTimeUtc(result.Path));
                    if (Warned.TryGetValue(result.Path, out var seen) && seen == stamp)
                    {
                        continue;
                    }

                    Warned[result.Path] = stamp;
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

    // ioctl is variadic too; x86-64 and Linux arm64 pass variadic arguments in registers like fixed ones.
    [LibraryImport("libc", EntryPoint = "ioctl", SetLastError = true)]
    private static partial int Ioctl(int fd, nuint request, Fiemap* map);

    /// <summary><c>struct fiemap</c> of linux/fiemap.h without its trailing extents (32 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Fiemap
    {
        public ulong Start;
        public ulong Length;
        public uint Flags;
        public uint MappedExtents;
        public uint ExtentCount;
        public uint Reserved;
    }

    /// <summary><c>struct fiemap_extent</c> of linux/fiemap.h (56 bytes).</summary>
    [StructLayout(LayoutKind.Sequential, Size = 56)]
    private struct FiemapExtent
    {
        public ulong Logical;
        public ulong Physical;
        public ulong Length;
        public ulong Reserved0;
        public ulong Reserved1;
        public uint Flags;
    }

    /// <summary><c>struct log2phys</c> of sys/fcntl.h (<c>#pragma pack(4)</c>: 20 bytes).</summary>
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct Log2Phys
    {
        public uint Flags;
        public long ContigBytes;
        public long DevOffset;
    }
}
