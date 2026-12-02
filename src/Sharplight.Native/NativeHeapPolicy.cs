using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>
/// Lets an idle engine give freed native memory back (#681). glibc raises its trim threshold up to 64 MiB each time a large block it
/// mapped on its own is freed (the "dynamic mmap threshold"), and its per-thread arenas only shrink their top past that threshold;
/// <c>malloc_trim</c> does not shrink them. The NVIDIA Vulkan driver's and Slang's compile threads leave such tops in dozens of arenas,
/// so after a prepare and an unload about 450 MiB that malloc counts as free stayed resident. A fixed threshold keeps them trimmed.
/// </summary>
/// <remarks>
/// macOS (#809): the default allocator of current releases (xzone malloc) hands freed spans to the kernel's deferred-reclaim ring
/// and keeps them in the process footprint until the system runs short of memory; <c>malloc_zone_pressure_relief</c> returns nothing
/// there and no other call flushes it. After a Metal prepare that is ~530 MiB of freed Slang and compiler memory. Only the process
/// environment changes it, read when the process starts: <c>MallocSpaceEfficient=1</c> (or <c>MallocLargeCache=0</c>). The library
/// cannot set it for its host, so it reports which policy is in effect.
/// </remarks>
internal static partial class NativeHeapPolicy
{
    /// <summary>The trim threshold the engine sets: glibc's own default, which the dynamic threshold would otherwise raise.</summary>
    public const int TrimThresholdBytes = 128 * 1024;

    private const int MallocTrimThreshold = -1; // M_TRIM_THRESHOLD in malloc.h
    private static readonly Lazy<string> s_result = new(Decide);

    /// <summary>
    /// Linux: fixes glibc's trim threshold at <see cref="TrimThresholdBytes"/> (once per process), unless the host chose one
    /// (<c>MALLOC_TRIM_THRESHOLD_</c>, <c>MALLOC_MMAP_THRESHOLD_</c>, <c>GLIBC_TUNABLES</c> with <c>glibc.malloc.trim_threshold</c> /
    /// <c>mmap_threshold</c>) or <c>SHARPLIGHT_MALLOC_TRIM_THRESHOLD</c> says otherwise (bytes, or <c>off</c> to leave glibc's
    /// dynamic threshold). Returns what was done, for the log.
    /// </summary>
    public static string Apply() => s_result.Value;

    private static string Decide()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsMacCatalyst())
        {
            return DescribeMacOS(Environment.GetEnvironmentVariable);
        }

        if (!OperatingSystem.IsLinux())
        {
            return "native heap: the system's policy";
        }

        int bytes = TrimThresholdBytes;
        string? requested = FeatureToggles.Read("SHARPLIGHT_MALLOC_TRIM_THRESHOLD");
        if (!string.IsNullOrWhiteSpace(requested))
        {
            if (string.Equals(requested.Trim(), "off", StringComparison.OrdinalIgnoreCase))
            {
                return "native heap: glibc's dynamic trim threshold (SHARPLIGHT_MALLOC_TRIM_THRESHOLD=off)";
            }

            if (!int.TryParse(requested, out bytes) || bytes < 0)
            {
                return $"native heap: SHARPLIGHT_MALLOC_TRIM_THRESHOLD '{requested}' is not a byte count; left glibc's policy";
            }
        }
        else if (HostChoseThreshold())
        {
            return "native heap: the host's malloc thresholds (environment)";
        }

        try
        {
            return MallOpt(MallocTrimThreshold, bytes) == 1
                ? $"native heap: trim threshold {bytes} bytes"
                : "native heap: mallopt refused the trim threshold";
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return "native heap: no mallopt";
        }
    }

    /// <summary>The macOS log line: whether the process environment lets malloc return freed memory (#809).</summary>
    /// <param name="variable">Reads an environment variable.</param>
    internal static string DescribeMacOS(Func<string, string?> variable)
    {
        if (IsOne(variable("MallocSpaceEfficient")))
        {
            return "native heap: MallocSpaceEfficient=1 (freed memory goes back to macOS)";
        }

        if (variable("MallocLargeCache")?.Trim() == "0")
        {
            return "native heap: MallocLargeCache=0 (freed memory goes back to macOS)";
        }

        return "native heap: macOS malloc keeps freed memory until the system needs it (after a Metal prepare ~500 MiB of the footprint); "
            + "start the process with MallocSpaceEfficient=1 to return it";
    }

    private static bool IsOne(string? value) => value?.Trim() == "1";

    private static bool HostChoseThreshold()
    {
        if (Environment.GetEnvironmentVariable("MALLOC_TRIM_THRESHOLD_") is not null
            || Environment.GetEnvironmentVariable("MALLOC_MMAP_THRESHOLD_") is not null)
        {
            return true;
        }

        string tunables = Environment.GetEnvironmentVariable("GLIBC_TUNABLES") ?? "";
        return tunables.Contains("glibc.malloc.trim_threshold", StringComparison.Ordinal)
            || tunables.Contains("glibc.malloc.mmap_threshold", StringComparison.Ordinal);
    }

    [LibraryImport("libc", EntryPoint = "mallopt")]
    private static partial int MallOpt(int parameter, int value);
}
