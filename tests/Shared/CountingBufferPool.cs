namespace Sharplight.Tests;

/// <summary>
/// A <see cref="BufferPool"/> (test projects see its internals, hence <c>protected internal</c> overrides) that counts what it hands out and takes back (#1505, docs/api/buffers.md): the "results go back to the pool on
/// Dispose" tests pass it where a pool is configured (<c>TaskLoadOptions.BufferPool</c>, a registered <see cref="BufferPool"/>, an encoder's
/// constructor) and check <see cref="Outstanding"/> after disposing the results. Rents fresh arrays (no reuse) and records returned ones, so a
/// double return or a foreign array fails the test.
/// </summary>
internal sealed class CountingBufferPool : BufferPool
{
    private readonly HashSet<object> _out = new(ReferenceEqualityComparer.Instance);
    private readonly Lock _lock = new();

    /// <summary>Arrays rented so far.</summary>
    public int Rented { get; private set; }

    /// <summary>Arrays returned so far.</summary>
    public int Returned { get; private set; }

    /// <summary>Arrays rented and not yet returned.</summary>
    public int Outstanding
    {
        get
        {
            lock (_lock)
            {
                return _out.Count;
            }
        }
    }

    protected internal override T[] RentArray<T>(int minimumLength)
    {
        var array = new T[minimumLength];
        lock (_lock)
        {
            _out.Add(array);
            Rented++;
        }

        return array;
    }

    protected internal override void ReturnArray<T>(T[] array)
    {
        lock (_lock)
        {
            if (!_out.Remove(array))
            {
                throw new InvalidOperationException("An array was returned twice or was not rented from this pool.");
            }

            Returned++;
        }
    }
}
