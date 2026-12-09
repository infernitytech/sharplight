using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;

namespace Sharplight.Hosting.Tests;

/// <summary><see cref="HostStatus.ToJson"/> / <see cref="HostStatus.FromJson"/> round-trip, with the null members <c>ToJson</c> leaves out (#2513).</summary>
public sealed class HostStatusJsonTests
{
    [Fact]
    public void RoundTripsWithNullReserveBytesAndOptionalMembersLeftOut()
    {
        var statistics = new ModelLoadStatistics(
            new Dictionary<LoadStage, TimeSpan> { [LoadStage.Compiling] = TimeSpan.FromSeconds(2) },
            [new DeviceLoadStatistics("GPU 0", "cuda", new DeviceCodeStatistics(5, 2, 4, 3, 0, TimeSpan.FromMilliseconds(120)))],
            1);
        var status = new HostStatus
        {
            Timestamp = new DateTimeOffset(2026, 12, 9, 10, 0, 0, TimeSpan.Zero),
            ReserveBytes = null,
            MaxLoadedModels = 0,
            Devices =
            [
                new DeviceStatus
                {
                    Id = "gpu:0", Name = "GPU 0", IsGpu = true, IsOpen = true, TotalBytes = 100, UsedBytes = 40, FreeBytes = 60,
                    AvailableBytes = 50, ReserveBytes = 10, ModelBytes = 30, IsExact = true, Models = ["chat"],
                },
            ],
            Models =
            [
                new HostedModelStatus
                {
                    Name = "chat", Kind = HostedModelKind.Chat, State = ModelState.Loaded, Devices = ["gpu:0"],
                    LoadedAt = new DateTimeOffset(2026, 12, 9, 9, 0, 0, TimeSpan.Zero), LoadStatistics = statistics,
                    ExpertCache = null, ExpertReadBytesPerSecond = null, Task = null, Error = null, LastUsed = null,
                },
                new HostedModelStatus { Name = "embed", Kind = HostedModelKind.Embedding, State = ModelState.Unloaded },
            ],
        };

        string json = status.ToJson();
        Assert.DoesNotContain("\"reserveBytes\":null", json, StringComparison.Ordinal);

        var again = HostStatus.FromJson(json);
        Assert.Null(again.ReserveBytes);
        Assert.Equal(status.Timestamp, again.Timestamp);
        var device = Assert.Single(again.Devices);
        Assert.Equal(status.Devices[0] with { Models = device.Models }, device);
        Assert.Equal(["chat"], device.Models);
        Assert.Equal(2, again.Models.Count);
        var chat = again.Models[0];
        Assert.Equal((ModelState.Loaded, status.Models[0].LoadedAt), (chat.State, chat.LoadedAt));
        Assert.Null(chat.LastUsed);
        Assert.Null(chat.ExpertCache);
        Assert.Null(chat.Task);
        var loaded = Assert.IsType<ModelLoadStatistics>(chat.LoadStatistics);
        Assert.Equal(TimeSpan.FromSeconds(2), loaded.TimeOf(LoadStage.Compiling));
        Assert.Equal(statistics.Devices, loaded.Devices);
        Assert.Equal(1, loaded.ModelArtifactEntries);
        Assert.Null(again.Models[1].LoadStatistics);
        Assert.Equal(HostedModelKind.Embedding, again.Models[1].Kind);

        // A configured reserve still round-trips.
        Assert.Equal(1L << 30, HostStatus.FromJson((status with { ReserveBytes = 1L << 30 }).ToJson()).ReserveBytes);
    }

    [Fact]
    public void RoundTripsExpertCacheStatistics()
    {
        var status = new HostStatus
        {
            Timestamp = DateTimeOffset.UnixEpoch, ReserveBytes = null, MaxLoadedModels = 1, Devices = [],
            Models = [new HostedModelStatus { Name = "moe", Kind = HostedModelKind.Chat, State = ModelState.Loaded, ExpertsFromDisk = true, ExpertCache = default(ExpertCacheStatistics), ExpertReadBytesPerSecond = 1.5 }],
        };
        var again = HostStatus.FromJson(status.ToJson());
        Assert.Equal(default(ExpertCacheStatistics), again.Models[0].ExpertCache);
        Assert.Equal(1.5, again.Models[0].ExpertReadBytesPerSecond);
    }
}
