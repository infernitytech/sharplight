using System.Globalization;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The activation arena of a lowered segment against the device's largest buffer (#1154). The arena is one allocation (activations are not
/// split, docs/hardware.md), so on a device whose <see cref="IComputeDevice.LargestWeightBuffer"/> is small (phones without sparse binding:
/// <c>max_memory_allocation</c>; Metal: <c>maxBufferLength</c>) an explicit, large <see cref="CompileOptions.MaxTokens"/> (rows per forward
/// pass, <c>TaskLoadOptions.MaxBatchTokens</c>) can lower an arena the device cannot allocate. The automatic rows per pass stay within the
/// limit (#766); an explicit value fails here, at compile time, naming the rows per pass and the largest that fits, instead of failing at the
/// allocation with the allocator's generic message. The GPU devices and their compile-only profile devices check after lowering, so
/// precompiling for a phone profile reports it too.
/// </summary>
internal static class ActivationArenaLimit
{
    /// <summary>Throws when an activation buffer of <paramref name="program"/> exceeds <paramref name="largestBuffer"/>.</summary>
    /// <param name="program">The lowered segment.</param>
    /// <param name="segment">The segment's index (for the message).</param>
    /// <param name="options">The options it was lowered with (<see cref="CompileOptions.MaxTokens"/> are the rows per pass).</param>
    /// <param name="largestBuffer">The device's <see cref="IComputeDevice.LargestWeightBuffer"/>.</param>
    /// <param name="device">The device's name.</param>
    /// <exception cref="DeviceOutOfMemoryException">The arena exceeds the largest buffer.</exception>
    public static void Check(KernelProgram program, int segment, CompileOptions options, long largestBuffer, string device)
    {
        if (largestBuffer == long.MaxValue)
        {
            return;
        }

        long arena = program.Buffers.Where(b => b.Kind == BufferKind.Activations).Select(b => b.Bytes).DefaultIfEmpty().Max();
        if (arena <= largestBuffer)
        {
            return;
        }

        throw new DeviceOutOfMemoryException(device, $"the activation arena of segment {segment}", arena,
            Details(arena, largestBuffer, options.MaxTokens, program.Symbols.Contains(WellKnown.TokenSymbol)));
    }

    /// <summary>
    /// The message: the arena is one allocation above the largest buffer; with rows-dependent activations, the rows per pass and the largest
    /// that fits (<see cref="FittingRows"/>).
    /// </summary>
    internal static string Details(long arena, long largestBuffer, long rows, bool dependsOnRows)
    {
        string limit = Mib(largestBuffer);
        if (!dependsOnRows || rows <= 1)
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"The arena is one allocation and exceeds the device's largest buffer ({limit}; activations are not split).");
        }

        long fit = FittingRows(arena, largestBuffer, rows);
        return string.Create(CultureInfo.InvariantCulture,
            $"The arena is one allocation and at {rows} rows per forward pass it exceeds the device's largest buffer ({limit}; activations are not split). "
            + $"Use at most {fit} rows per pass (TaskLoadOptions.MaxBatchTokens, hosting maxBatchTokens, CLI --batch-tokens), or leave it automatic (0), which keeps the arena within the largest buffer.");
    }

    /// <summary>
    /// The rows per pass that fit: <paramref name="rows"/> halved until the arena, scaled with the rows, is within the limit. The arena of a
    /// pass is the rows' activations (it grows with the rows: Llama-3.2-3B on the Android Adreno profile 288 / 576 / 1,152 MiB at 2,048 /
    /// 4,096 / 8,192 rows, docs/hardware.md), so the scaled size is what the halved rows lower.
    /// </summary>
    internal static long FittingRows(long arena, long largestBuffer, long rows)
    {
        long fit = rows;
        while (fit > 1 && (double)arena * fit / rows > largestBuffer)
        {
            fit /= 2;
        }

        return fit;
    }

    private static string Mib(long bytes) => (bytes / 1048576.0).ToString("0.##", CultureInfo.InvariantCulture) + " MiB";
}
