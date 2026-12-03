using Sharplight.Runtime.Experts;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A choice of how experts left on disk are read (<see cref="ExpertReaderKind"/>).</summary>
/// <param name="Value">The reader.</param>
/// <param name="Name">Shown in the picker.</param>
/// <param name="Description">What the choice does, for the tooltip.</param>
internal sealed record ExpertReaderChoice(ExpertReaderKind Value, string Name, string Description)
{
    /// <summary>The choices, the engine's default first.</summary>
    public static IReadOnlyList<ExpertReaderChoice> All { get; } =
    [
        new(ExpertReaderKind.Auto, "Automatic", "io_uring on Linux, a thread pool elsewhere."),
        new(ExpertReaderKind.IoUring, "io_uring", "Asynchronous reads through io_uring (Linux kernels that allow it)."),
        new(ExpertReaderKind.Threads, "Threads", "Blocking reads on a pool of threads."),
    ];
}
