namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// A model lease held by several parties (a chat stream and the spoken answer whose audio is decoded after it, #1180): released when the creator and every
/// <see cref="Share"/> were disposed.
/// </summary>
/// <param name="lease">The lease; disposed with the last holder.</param>
internal sealed class SharedLease(IDisposable lease) : IDisposable
{
    private int _holders = 1;

    /// <summary>Takes another hold on the lease; dispose it to let go.</summary>
    /// <returns>The hold (disposing it twice lets go once).</returns>
    public IDisposable Share()
    {
        Interlocked.Increment(ref _holders);
        return new Hold(this);
    }

    /// <summary>Lets go of the creator's hold.</summary>
    public void Dispose() => Release();

    private void Release()
    {
        if (Interlocked.Decrement(ref _holders) == 0)
        {
            lease.Dispose();
        }
    }

    private sealed class Hold(SharedLease owner) : IDisposable
    {
        private int _released;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _released, 1) == 0)
            {
                owner.Release();
            }
        }
    }
}
