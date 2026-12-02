using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

public sealed class FakeLoader : IHostedModelLoader
{
    private readonly FakePool _pool;
    private readonly long _bytes;
    private readonly bool _offload;
    /// <summary>What <see cref="IPreparedModel.ShrinkableTo"/> reports (null: the model cannot shrink its caches).</summary>
    public long? ShrinkableTo { get; init; }
    public int Prepares, Loads;
    public long? LastLimit;
    public Func<FakeBatchDecoder>? MakeDecoder;
    public TimeSpan LoadDelay;
    /// <summary>When set, every load throws it (a new instance per load).</summary>
    public Func<Exception>? LoadError;
    /// <summary>When set, a load signals <see cref="LoadStarted"/> and then blocks until this is set or the load is cancelled.</summary>
    public ManualResetEventSlim? LoadGate;
    public ManualResetEventSlim LoadStarted { get; } = new();
    /// <summary>Loads that ended with a cancellation (after <see cref="LoadStarted"/>).</summary>
    public int CanceledLoads;
    public string Reply = "ok";
    /// <summary>Runs when a load has finished, before the host publishes its instance (races with the host's cancels).</summary>
    public Action? AfterLoad;
    public List<FakeLoaded> Instances { get; } = [];
    public FakeLoader(FakePool pool, long bytes, bool offload = false)
    {
        _pool = pool;
        _bytes = bytes;
        _offload = offload;
    }
    public ModelKind Kind { get; init; } = ModelKind.Chat;

    public IPreparedModel Prepare(CancellationToken cancellationToken)
    {
        Interlocked.Increment(ref Prepares);
        return new Prepared(this);
    }

    private sealed class Prepared(FakeLoader o) : IPreparedModel
    {
        public IReadOnlyList<MemoryRequirement> Requirements => [new MemoryRequirement(o._pool, o._bytes)];
        public bool CanOffload => o._offload;
        public long? ShrinkableTo => o.ShrinkableTo;
        public LoadedModel Load(long? limit) => Load(limit, CancellationToken.None);

        public LoadedModel Load(long? limit, CancellationToken cancellationToken)
        {
            Interlocked.Increment(ref o.Loads);
            o.LastLimit = limit;
            if (o.LoadError is { } error)
            {
                throw error();
            }

            if (o.LoadDelay > TimeSpan.Zero)
            {
                Thread.Sleep(o.LoadDelay);
            }

            o.LoadStarted.Set();
            if (o.LoadGate is { } gate)
            {
                try
                {
                    gate.Wait(cancellationToken);
                }
                catch (OperationCanceledException)
                {
                    Interlocked.Increment(ref o.CanceledLoads);
                    throw;
                }
            }

            long bytes = limit is { } l ? Math.Min(l, o._bytes) : o._bytes;
            var dec = o.MakeDecoder?.Invoke() ?? new FakeBatchDecoder(2);
            dec.Script(o.Reply);
            var inst = new FakeLoaded(o._pool, bytes, o.Kind, dec);
            lock (o.Instances)
            {
                o.Instances.Add(inst);
            }

            o.AfterLoad?.Invoke();

            return inst;
        }

        public void Dispose()
        {
        }
    }
}
