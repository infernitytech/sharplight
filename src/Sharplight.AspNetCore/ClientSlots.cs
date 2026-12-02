using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace Sharplight.AspNetCore;

/// <summary>
/// The free clients of one model for clients that run one long stream at a time: a conversation client runs one conversation at a time (its own state over the
/// model), a speech recognizer one live transcription. A request takes a client for the length of its stream and the next one waits for a free client. A hosted model
/// with several clients (<c>slots</c>) runs that many at once. Short requests (an uploaded recording) do not take a client: <see cref="Share"/> picks the least busy one,
/// which queues them between the passes of its stream.
/// </summary>
/// <typeparam name="TClient">The client type.</typeparam>
internal sealed class ClientSlots<TClient>
    where TClient : class
{
    // One pool per client list, keyed by its first client (the lists of a loaded model are stable; a reloaded model has new clients and a new pool).
    private static readonly ConditionalWeakTable<TClient, ClientSlots<TClient>> s_pools = [];

    private readonly IReadOnlyList<TClient> _clients;
    private readonly SemaphoreSlim _free;
    private readonly ConcurrentQueue<int> _idle;
    private readonly Lock _load = new();
    private readonly bool[] _streaming;
    private readonly int[] _shared;

    private ClientSlots(IReadOnlyList<TClient> clients)
    {
        _clients = [.. clients];
        _idle = new ConcurrentQueue<int>(Enumerable.Range(0, clients.Count));
        _free = new SemaphoreSlim(clients.Count, clients.Count);
        _streaming = new bool[clients.Count];
        _shared = new int[clients.Count];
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

        if (!_idle.TryDequeue(out int index))
        {
            _free.Release();
            throw new InvalidOperationException("The client pool lost track of its clients.");
        }

        lock (_load)
        {
            _streaming[index] = true;
        }

        return new Slot(this, index);
    }

    /// <summary>
    /// The client a short request runs on without taking it from the pool: the first with no stream and the fewest short requests in flight, else the one
    /// with the fewest short requests (it queues the request between the passes of its stream). Sequential requests stay on the first client, so only it
    /// compiles its graphs. Disposing the result ends the request's count.
    /// </summary>
    public Shared Share()
    {
        int best = 0;
        lock (_load)
        {
            long bestLoad = long.MaxValue;
            for (int i = 0; i < _clients.Count; i++)
            {
                long load = (_streaming[i] ? 1L << 32 : 0) + _shared[i];
                if (load < bestLoad)
                {
                    best = i;
                    bestLoad = load;
                }
            }

            _shared[best]++;
        }

        return new Shared(this, best);
    }

    /// <summary>A client taken from the pool; disposing returns it.</summary>
    public sealed class Slot : IDisposable
    {
        private readonly int _index;
        private ClientSlots<TClient>? _owner;

        internal Slot(ClientSlots<TClient> owner, int index)
        {
            _owner = owner;
            _index = index;
            Client = owner._clients[index];
        }

        /// <summary>The client, for this request only.</summary>
        public TClient Client { get; }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _owner, null) is { } owner)
            {
                lock (owner._load)
                {
                    owner._streaming[_index] = false;
                }

                owner._idle.Enqueue(_index);
                owner._free.Release();
            }
        }
    }

    /// <summary>A client a short request runs on (<see cref="Share"/>); disposing ends the request's count.</summary>
    public sealed class Shared : IDisposable
    {
        private readonly int _index;
        private ClientSlots<TClient>? _owner;

        internal Shared(ClientSlots<TClient> owner, int index)
        {
            _owner = owner;
            _index = index;
            Client = owner._clients[index];
        }

        /// <summary>The client.</summary>
        public TClient Client { get; }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _owner, null) is { } owner)
            {
                lock (owner._load)
                {
                    owner._shared[_index]--;
                }
            }
        }
    }
}
