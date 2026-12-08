using System.Runtime.InteropServices;

namespace Sharplight;

/// <summary>Array views of the read-only buffers the public results expose, for the engine's array-based internals.</summary>
internal static class MemoryArrays
{
    /// <summary>
    /// The array behind <paramref name="memory"/> when it covers a whole array (no copy; callers must not modify it), otherwise a copy. Results and
    /// requests hand their buffers over as <see cref="ReadOnlyMemory{T}"/> over arrays, so this is the zero-copy path back for the engine's internals.
    /// </summary>
    /// <param name="memory">The buffer.</param>
    internal static T[] AsArray<T>(this ReadOnlyMemory<T> memory)
        => MemoryMarshal.TryGetArray(memory, out ArraySegment<T> segment) && segment.Offset == 0 && segment.Count == segment.Array!.Length
            ? segment.Array
            : memory.ToArray();

    /// <summary>
    /// The array behind <paramref name="memory"/> when it starts at index 0 (it may be longer, as rented arrays are: index only below
    /// <c>memory.Length</c>), otherwise a copy. For array-indexed internals (resizers, <c>Parallel.For</c> bodies) that read pooled images
    /// without copying them.
    /// </summary>
    /// <param name="memory">The buffer.</param>
    internal static T[] Indexable<T>(ReadOnlyMemory<T> memory)
        => MemoryMarshal.TryGetArray(memory, out ArraySegment<T> segment) && segment.Offset == 0 ? segment.Array! : memory.ToArray();

    /// <summary>The writable form of <see cref="Indexable{T}(ReadOnlyMemory{T})"/> for buffers the engine rented itself.</summary>
    /// <param name="memory">The buffer.</param>
    internal static T[] Indexable<T>(Memory<T> memory) => Indexable((ReadOnlyMemory<T>)memory);
}
