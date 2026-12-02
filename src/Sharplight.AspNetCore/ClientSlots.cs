using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace Sharplight.AspNetCore;

/// <summary>
/// The free clients of one model for clients that run one long stream at a time: a conversation client runs one conversation at a time (its own state over the
/// model), a speech recognizer one live transcription. A request takes a client for the length of its stream and the next one waits for a free client. A hosted model
/// with several clients (<c>slots</c>) runs that many at once.
/// </summary>
/// <typeparam name="TClient">The client type.</typeparam>
internal sealed class ClientSlots<TClient>
    where TClient : class
{
    // One pool per client list, keyed by its first client (the lists of a loaded model are stable; a reloaded model has new clients and a new pool).
    private static readonly ConditionalWeakTable<TClient, ClientSlots<TClient>> s_pools = [];

    private readonly SemaphoreSlim _free;
    private readonly ConcurrentQueue<TClient> _idle;

    private ClientSlots(IReadOnlyList<TClient> clients)
    {
        _idle = new ConcurrentQueue<TClient>(clients);
        _free = new SemaphoreSlim(clients.Count, clients.Count);
    }

    /// <summary>The pool of <paramref name="clients"/> (created on first use).</summary>
    /// <param name="clients">The model's clients, at least one, in a fixed order.</param>
    public static ClientSlots<TClient> For(IReadOnlyList<TClient> clients)
    {
        ArgumentOutOfRangeException.ThrowIfZero(clients.Count);
        return s_pools.GetValue(clients[0], _ => new ClientSlots<TClient>(clients));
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
            throw new InvalidOperationException("The client pool lost track of its clients.");
        }

        return new Slot(this, client);
    }

    /// <summary>A client taken from the pool; disposing returns it.</summary>
    public sealed class Slot : IDisposable
    {
        private ClientSlots<TClient>? _owner;

        internal Slot(ClientSlots<TClient> owner, TClient client)
        {
            _owner = owner;
            Client = client;
        }

        /// <summary>The client, for this request only.</summary>
        public TClient Client { get; }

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
