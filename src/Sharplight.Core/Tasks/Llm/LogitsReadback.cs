using System.Runtime.InteropServices;
using Sharplight.Runtime;

namespace Sharplight.Llm;

/// <summary>
/// Size arithmetic of reading several rows of logits back from a compiled graph (#2282). The rows' floats fit a .NET array up to
/// <see cref="MaxRows"/>, but their byte count can pass <see cref="int.MaxValue"/> well before that (2,048 rows of a 262,144-token
/// vocabulary are 2^31 bytes), and a <see cref="Span{T}"/> of bytes cannot be that long: the logits are read in row ranges of at most
/// <see cref="RowsPerRead"/> rows, each at its byte offset.
/// </summary>
internal static class LogitsReadback
{
    private const int FloatBytes = sizeof(float);

    /// <summary>The most logits rows of <paramref name="vocabulary"/> entries one float array (<see cref="Array.MaxLength"/>) holds.</summary>
    public static int MaxRows(int vocabulary)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vocabulary, 1);
        return Array.MaxLength / vocabulary;
    }

    /// <summary>Rejects more logits rows per pass than <see cref="MaxRows"/>, naming the largest the vocabulary allows.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="rows"/> is more than <see cref="MaxRows"/>.</exception>
    public static void CheckRows(int rows, int vocabulary, string parameter)
    {
        int max = MaxRows(vocabulary);
        if (rows > max)
        {
            throw new ArgumentOutOfRangeException(parameter, rows,
                $"At most {max} logits rows per pass fit one buffer for a {vocabulary}-token vocabulary (maxLogitsRows <= {max}).");
        }
    }

    /// <summary>The most logits rows of <paramref name="vocabulary"/> entries whose bytes one <see cref="Span{T}"/> of bytes holds (at least 1).</summary>
    public static int RowsPerRead(int vocabulary)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(vocabulary, 1);
        return (int)Math.Max(1, int.MaxValue / ((long)vocabulary * FloatBytes));
    }

    /// <summary>Bytes of <paramref name="rows"/> logits rows of <paramref name="vocabulary"/> entries (the byte offset of row <paramref name="rows"/>).</summary>
    public static long ByteCount(int rows, int vocabulary) => (long)rows * vocabulary * FloatBytes;

    /// <summary>
    /// The row ranges one read-back of <paramref name="rows"/> rows is split into: each range's first row, row count and byte offset in the
    /// output, every range's bytes at most <see cref="int.MaxValue"/>.
    /// </summary>
    public static IEnumerable<(int FirstRow, int Rows, long ByteOffset)> Ranges(int rows, int vocabulary)
    {
        int per = RowsPerRead(vocabulary);
        for (int first = 0; first < rows; first += per)
        {
            yield return (first, Math.Min(per, rows - first), ByteCount(first, vocabulary));
        }
    }

    /// <summary>
    /// Reads the first <paramref name="rows"/> rows of the <c>[rows, vocabulary]</c> float output <paramref name="output"/> into
    /// <paramref name="destination"/>: one read when their bytes fit a span, row ranges at their byte offsets otherwise.
    /// </summary>
    public static void Read(CompiledModel compiled, string output, int rows, int vocabulary, Span<float> destination)
    {
        if (ByteCount(rows, vocabulary) <= int.MaxValue)
        {
            compiled.GetOutput<float>(output, destination[..(rows * vocabulary)]);
            return;
        }

        foreach (var (first, count, offset) in Ranges(rows, vocabulary))
        {
            compiled.GetOutput(output, offset, MemoryMarshal.AsBytes(destination.Slice(first * vocabulary, count * vocabulary)));
        }
    }
}
