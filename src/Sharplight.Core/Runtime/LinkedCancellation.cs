namespace Sharplight.Runtime;

/// <summary>
/// The token of a model's lifetime: one token that is cancelled when either of two is, without a linked source when one of them can
/// never be cancelled. The owner (a loaded model) disposes it with itself.
/// </summary>
internal sealed class LinkedCancellation : IDisposable
{
    private readonly CancellationTokenSource? _source;

    private LinkedCancellation(CancellationToken token, CancellationTokenSource? source)
    {
        Token = token;
        _source = source;
    }

    /// <summary>The combined token.</summary>
    public CancellationToken Token { get; }

    /// <summary>A token cancelled when <paramref name="first"/> or <paramref name="second"/> is.</summary>
    /// <param name="first">A token, often <see cref="CancellationToken.None"/>.</param>
    /// <param name="second">Another token, often <see cref="CancellationToken.None"/>.</param>
    public static LinkedCancellation Of(CancellationToken first, CancellationToken second)
    {
        if (!second.CanBeCanceled || first == second)
        {
            return new LinkedCancellation(first, null);
        }

        if (!first.CanBeCanceled)
        {
            return new LinkedCancellation(second, null);
        }

        var source = CancellationTokenSource.CreateLinkedTokenSource(first, second);
        return new LinkedCancellation(source.Token, source);
    }

    /// <summary>Unregisters the linked source from its two tokens.</summary>
    public void Dispose() => _source?.Dispose();
}
