using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// The free conversation clients of one model: a conversation client runs one conversation at a time (its own state over the model), so a request takes a client for
/// the length of its conversation and the next one waits for a free client. A hosted model with several clients (<c>slots</c>) runs that many at once.
/// </summary>
internal sealed class ConversationSlots
{
    // One pool per client list, keyed by its first client (the lists of a loaded model are stable; a reloaded model has new clients and a new pool).
    private static readonly ConditionalWeakTable<ISpeechConversation, ConversationSlots> s_pools = [];

    private readonly SemaphoreSlim _free;
    private readonly ConcurrentQueue<ISpeechConversation> _idle;

    private ConversationSlots(IReadOnlyList<ISpeechConversation> clients)
    {
        _idle = new ConcurrentQueue<ISpeechConversation>(clients);
        _free = new SemaphoreSlim(clients.Count, clients.Count);
    }

    /// <summary>The pool of <paramref name="clients"/> (created on first use).</summary>
    /// <param name="clients">The model's conversation clients, at least one, in a fixed order.</param>
    public static ConversationSlots For(IReadOnlyList<ISpeechConversation> clients)
    {
        ArgumentOutOfRangeException.ThrowIfZero(clients.Count);
        return s_pools.GetValue(clients[0], _ => new ConversationSlots(clients));
    }

    /// <summary>Takes a free client, waiting up to <paramref name="wait"/>; <see langword="null"/> when none became free in time.</summary>
    /// <param name="wait">The longest wait (<see cref="Timeout.InfiniteTimeSpan"/>: no limit).</param>
    /// <param name="cancellationToken">Stops the wait.</param>
    public async Task<Slot?> TryAcquireAsync(TimeSpan wait, CancellationToken cancellationToken)
    {
        if (!await _free.WaitAsync(wait, cancellationToken))
        {
            return null;
        }

        if (!_idle.TryDequeue(out var client))
        {
            _free.Release();
            throw new InvalidOperationException("The conversation pool lost track of its clients.");
        }

        return new Slot(this, client);
    }

    /// <summary>A client taken from the pool; disposing returns it.</summary>
    public sealed class Slot : IDisposable
    {
        private ConversationSlots? _owner;

        internal Slot(ConversationSlots owner, ISpeechConversation client)
        {
            _owner = owner;
            Client = client;
        }

        /// <summary>The client, for this request only.</summary>
        public ISpeechConversation Client { get; }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _owner, null) is { } owner)
            {
                owner._idle.Enqueue(Client);
                owner._free.Release();
            }
        }
    }
}
