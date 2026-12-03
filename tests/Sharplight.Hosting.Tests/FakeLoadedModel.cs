using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>A loaded model that only holds memory of a <see cref="FakePool"/>.</summary>
public sealed class FakeLoadedModel : LoadedModel
{
    private readonly FakePool _pool;
    private readonly long _bytes;
    private bool _disposed;

    public FakeLoadedModel(FakePool pool, long bytes, HostedModelKind kind)
    {
        _pool = pool;
        _bytes = bytes;
        Kind = kind;
        pool.Charge(bytes);
    }

    public override HostedModelKind Kind { get; }

    public override long ResidentBytes => _bytes;

    /// <summary>Fixed statistics: 2 s reading, 3 s compiling, 10 kernels (4 from caches) on one GPU.</summary>
    public override ModelLoadStatistics? LoadStatistics { get; } = new(
        new Dictionary<LoadStage, TimeSpan> { [LoadStage.Reading] = TimeSpan.FromSeconds(2), [LoadStage.Compiling] = TimeSpan.FromSeconds(3) },
        [new DeviceLoadStatistics("Fake GPU", "fake", new DeviceCodeStatistics(10, 4, 8, 6, 1, TimeSpan.FromMilliseconds(250)))], 3);

    public override void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _pool.Charge(-_bytes);
    }
}
