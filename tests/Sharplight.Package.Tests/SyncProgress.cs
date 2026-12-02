namespace Sharplight.Package.Tests;

/// <summary>An <see cref="IProgress{T}"/> that calls its handler on the reporting thread (<see cref="Progress{T}"/> posts to the thread pool).</summary>
public sealed class SyncProgress<T>(Action<T> handler) : IProgress<T>
{
    public void Report(T value) => handler(value);
}
