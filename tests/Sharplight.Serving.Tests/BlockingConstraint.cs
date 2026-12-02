using Sharplight.Llm.Structured;

namespace Sharplight.Serving.Tests;

/// <summary>An unconstrained output whose <see cref="CreateMatcher"/> blocks until released: holds the engine's scheduler inside admission.</summary>
internal sealed class BlockingConstraint : IOutputConstraint, IDisposable
{
    /// <summary>Set when the scheduler entered <see cref="CreateMatcher"/>.</summary>
    public ManualResetEventSlim Entered { get; } = new();

    /// <summary>Lets <see cref="CreateMatcher"/> return.</summary>
    public ManualResetEventSlim Release { get; } = new();

    /// <inheritdoc/>
    public IConstraintMatcher CreateMatcher()
    {
        Entered.Set();
        Release.Wait();
        return null!;   // no matcher: the output is unconstrained
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        Release.Set();
        Entered.Dispose();
        Release.Dispose();
    }
}
