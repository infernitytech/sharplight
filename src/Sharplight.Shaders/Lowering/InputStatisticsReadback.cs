using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The backend-neutral part of a GPU segment's <see cref="MatMulInputStatistics"/> flush: downloads each
/// <see cref="InputStatisticsBuffer"/> of the program, adds it to its entry and zeroes the device sums.
/// </summary>
internal static class InputStatisticsReadback
{
    /// <summary>
    /// Registers <paramref name="program"/>'s statistics buffers with their collector (null when the program collects none).
    /// </summary>
    /// <param name="program">The lowered program.</param>
    /// <param name="flush">The segment's flush (waits for its work, then calls <see cref="AddTo"/>).</param>
    public static IDisposable? Register(KernelProgram program, Action flush)
        => program.InputStatistics.Count == 0 || program.InputStatisticsCollector is not { } statistics ? null : statistics.AddSource(flush);

    /// <summary>
    /// Registers <paramref name="program"/>'s statistics buffers with a flush that does nothing once the segment is disposed.
    /// </summary>
    /// <param name="program">The lowered program.</param>
    /// <param name="isDisposed">Whether the segment is disposed.</param>
    /// <param name="flushNow">The segment's flush (waits for its work, then calls <see cref="AddTo"/>).</param>
    public static IDisposable? Register(KernelProgram program, Func<bool> isDisposed, Action flushNow)
        => Register(program, () =>
        {
            if (isDisposed())
            {
                return;
            }

            flushNow();
        });

    /// <summary>Adds the device sums to the entries.</summary>
    /// <param name="program">The lowered program.</param>
    /// <param name="download">Copies a device buffer's first bytes into the span (the segment's work is complete).</param>
    /// <param name="zero">Zero-fills the device buffers (run after the downloads).</param>
    public static void AddTo(KernelProgram program, Action<BufferDecl, Span<byte>> download, Action<IReadOnlyList<BufferDecl>> zero)
    {
        if (program.InputStatistics.Count == 0)
        {
            return;
        }

        byte[] scratch = [];
        foreach (var s in program.InputStatistics)
        {
            if (scratch.Length < s.Bytes)
            {
                scratch = new byte[s.Bytes];
            }

            var bytes = scratch.AsSpan(0, checked((int)s.Bytes));
            download(s.Buffer, bytes);
            int n = s.Entry.SumSquares.Length;
            s.Entry.Add(MemoryMarshal.Cast<byte, float>(bytes[..(n * 4)]), MemoryMarshal.Cast<byte, float>(bytes.Slice(n * 4, n * 4)),
                MemoryMarshal.Cast<byte, uint>(bytes[(int)s.CountsOffset..]));
        }

        zero([.. program.InputStatistics.Select(s => s.Buffer)]);
    }
}
