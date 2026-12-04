using System.Buffers;
using System.Runtime.CompilerServices;

namespace Sharplight;

/// <summary>
/// A <see cref="BufferPool"/> over <see cref="ArrayPool{T}.Shared"/> (one pool per element type, process-wide). <see cref="BufferPool.Shared"/>
/// is an instance; create one with <see cref="ClearOnReturn"/> to wipe returned arrays (results of one tenant never visible to the next).
/// </summary>
public sealed class ArrayBufferPool : BufferPool
{
    /// <summary>
    /// Whether returned arrays are cleared. Default false; arrays of element types holding references are always cleared, so the pool keeps
    /// no objects alive.
    /// </summary>
    public bool ClearOnReturn { get; init; }

    /// <inheritdoc />
    protected internal override T[] RentArray<T>(int minimumLength) => ArrayPool<T>.Shared.Rent(minimumLength);

    /// <inheritdoc />
    protected internal override void ReturnArray<T>(T[] array)
        => ArrayPool<T>.Shared.Return(array, ClearOnReturn || RuntimeHelpers.IsReferenceOrContainsReferences<T>());
}
