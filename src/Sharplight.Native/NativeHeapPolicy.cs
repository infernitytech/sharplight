using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>
/// Lets an idle engine give freed native memory back (#681). glibc raises its trim threshold up to 64 MiB each time a large block it
/// mapped on its own is freed (the "dynamic mmap threshold"), and its per-thread arenas only shrink their top past that threshold;
/// <c>malloc_trim</c> does not shrink them. The NVIDIA Vulkan driver's and Slang's compile threads leave such tops in dozens of arenas,
/// so after a prepare and an unload about 450 MiB that malloc counts as free stayed resident. A fixed threshold keeps them trimmed.
/// </summary>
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
