namespace Sharplight;

/// <summary>
/// The pooled buffers an owner result (an <see cref="IDisposable"/> result type such as <c>RgbImage</c> or <c>DepthMap</c>, docs/api/buffers.md)
/// holds: disposing it returns them all. Results built from caller memory hold none. A <c>with</c> copy of a record result shares the instance,
/// so disposing either disposes both and the borrowed views of both throw afterwards. Thread-safe dispose; idempotent.
/// </summary>
internal sealed class ResultBuffers : IDisposable
{
    private IDisposable[] _owners;
    private int _disposed;

    private ResultBuffers(IDisposable[] owners) => _owners = owners;

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    /// <summary>A holder of <paramref name="owners"/> (null entries are skipped), or <see langword="null"/> when there is none.</summary>
    /// <param name="owners">The buffers the result takes over.</param>
    public static ResultBuffers? Of(params ReadOnlySpan<IDisposable?> owners)
    {
        int count = 0;
        foreach (var owner in owners)
        {
            if (owner is not null)
            {
                count++;
            }
        }

        if (count == 0)
        {
            return null;
        }

        var list = new IDisposable[count];
        count = 0;
        foreach (var owner in owners)
        {
            if (owner is not null)
            {
                list[count++] = owner;
            }
        }

        return new ResultBuffers(list);
    }

    /// <summary><paramref name="current"/> plus <paramref name="owner"/> (a new holder when <paramref name="current"/> is null).</summary>
    /// <param name="current">The holder so far, or null.</param>
    /// <param name="owner">The buffer to add.</param>
    public static ResultBuffers Add(ResultBuffers? current, IDisposable owner)
    {
        ArgumentNullException.ThrowIfNull(owner);
        if (current is null)
        {
            return new ResultBuffers([owner]);
        }

        ObjectDisposedException.ThrowIf(current.IsDisposed, current);
        current._owners = [.. current._owners, owner];
        return current;
    }

    /// <summary>Throws when <paramref name="buffers"/> is disposed: the guard of an owner result's borrowed views.</summary>
    /// <param name="buffers">The result's holder (null: caller memory, never invalid).</param>
    /// <param name="result">The result, named in the exception.</param>
    public static void ThrowIfDisposed(ResultBuffers? buffers, object result)
    {
        if (buffers is not null && buffers.IsDisposed)
        {
            throw new ObjectDisposedException(result.GetType().Name, "The result was disposed; its pooled buffers went back to the pool.");
        }
    }

    /// <summary>
    /// Takes the one buffer out when it is a <typeparamref name="T"/>: the holder counts as disposed afterwards (the result's views throw) and its
    /// <see cref="Dispose"/> no longer returns it. Null (nothing changes) when the holder has several buffers or another kind.
    /// </summary>
    /// <typeparam name="T">The owner type.</typeparam>
    public T? Detach<T>()
        where T : class, IDisposable
    {
        if (_owners.Length != 1 || _owners[0] is not T owner || Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return null;
        }

        _owners = [];
        return owner;
    }

    /// <summary>Returns every buffer. Idempotent.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        foreach (var owner in _owners)
        {
            owner.Dispose();
        }

        _owners = [];
    }
}
