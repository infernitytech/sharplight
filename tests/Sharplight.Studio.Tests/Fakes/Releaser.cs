namespace Sharplight.Studio.Tests.Fakes;

/// <summary>Runs an action when disposed (once).</summary>
/// <param name="release">The action.</param>
internal sealed class Releaser(Action release) : IDisposable
{
    private int _released;

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _released, 1) == 0)
        {
            release();
        }
    }
}
