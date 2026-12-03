using System.Text.Json.Serialization;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// How experts on disk are read (<see cref="Tasks.ExpertOptions.Reader"/>). In JSON (hosting files) the names, case-insensitive:
/// <c>auto</c>, <c>ioUring</c>, <c>threads</c>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<ExpertReaderKind>))]
public enum ExpertReaderKind
{
    /// <summary>The default: io_uring where the kernel offers it (Linux) and no read emulation is configured, otherwise threads.</summary>
    Auto,

    /// <summary>io_uring with O_DIRECT reads (Linux); falls back to threads, with a log line, where io_uring is unavailable.</summary>
    IoUring,

    /// <summary>Blocking reads on a pool of threads (every platform).</summary>
    Threads,
}
