using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// A request's token cancels its client's lazy compile (#647): <see cref="TaskModel.CompileComponent"/>
/// is cancelled by the request or the model, and the compiled graph is not tied to the request afterwards.
/// </summary>
public class RequestCompileCancellationTests
{
    private static (ComputeGraph Graph, TestGraph Builder) SmallGraph()
    {
        var tg = new TestGraph("encode");
        var x = tg.InF("x", TestGraph.T, 16);
        var h = tg.B.MatMul(x, tg.WF("w1", Kit.Rand(16 * 16, 1), 16, 16));
        tg.B.Output("y", tg.B.Unary("Tanh", h));
        return (tg.B.Build(), tg);
    }

    private static TaskModel Model(IComputeDevice device, CancellationToken modelToken = default)
    {
        var (graph, tg) = SmallGraph();
        var definition = new ModelDefinition
        {
            Architecture = "test",
            Name = "test",
            Weights = tg.Weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["encode"] = graph },
            Description = new ModelDescription { Kind = "feature-extraction", Components = [new ModelComponent { Role = "model", Graphs = ["encode"] }] },
        };
        var source = new ModelSource
        {
            Format = "test",
            Architecture = "test",
            Metadata = new Dictionary<string, object>(),
            Weights = new Dictionary<string, WeightInfo>(),
            Definition = definition,
        };
        var options = new TaskLoadOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            DeviceReserveBytes = 0,
            MaxBatchTokens = 4,
            ContextLength = 4,
            ModelPath = "test.model",
            FragmentationCheck = false,
        };
        var loader = new ModelLoader(new ModelImporterCatalog([new FixedImporter(source)]), new ArchitectureCatalog([]));
        return TaskModel.Load(loader, options, modelToken);
    }

    /// <summary>Opens every path as the one prebuilt <see cref="ModelSource"/>.</summary>
    private sealed class FixedImporter(ModelSource source) : IModelImporter
    {
        /// <inheritdoc/>
        public string Format => "test";

        /// <inheritdoc/>
        public bool CanOpen(string path) => true;

        /// <inheritdoc/>
        public ModelSource Open(string path) => source;
    }

    [Fact]
    public void CancelledRequest_Throws_AndTheModelStaysUsable()
    {
        var device = new TokenRecordingDevice(Kit.Device);
        using var model = Model(device, TestContext.Current.CancellationToken);
        using var request = new CancellationTokenSource();
        request.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => model.CompileComponent("model", null, null, cancellationToken: request.Token));
        Assert.False(model.CancellationToken.IsCancellationRequested);

        using var compiled = model.CompileComponent("model", null, null, cancellationToken: CancellationToken.None);
        Assert.NotNull(compiled);
    }

    [Fact]
    public void RequestCancelledDuringTheCompile_StopsIt_AndTheNextRequestCompilesAgain()
    {
        using var request = new CancellationTokenSource();
        var device = new TokenRecordingDevice(Kit.Device) { BeforeCompile = request.Cancel };
        using var model = Model(device, TestContext.Current.CancellationToken);
        Assert.ThrowsAny<OperationCanceledException>(() => model.CompileComponent("model", null, null, cancellationToken: request.Token));
        Assert.False(model.CancellationToken.IsCancellationRequested);

        device.BeforeCompile = null;
        using var next = new CancellationTokenSource();
        using var compiled = model.CompileComponent("model", null, null, cancellationToken: next.Token);
        Assert.NotNull(compiled);
    }

    [Fact]
    public void CompiledGraph_IsDetachedFromTheRequest_ButFollowsTheModel()
    {
        using var abandon = new CancellationTokenSource();
        var device = new TokenRecordingDevice(Kit.Device);
        using var model = Model(device, abandon.Token);
        using var request = new CancellationTokenSource();
        using var compiled = model.Compile(model.ComponentGraph("model"), null, null, null, request.Token);
        var kept = Assert.Single(device.Tokens);
        Assert.True(kept.CanBeCanceled);

        // The request ends after the compile: the cached graph's token (later uploads, streamed fills) is not cancelled.
        request.Cancel();
        Assert.False(kept.IsCancellationRequested);

        // Abandoning the model still cancels it.
        abandon.Cancel();
        Assert.True(kept.IsCancellationRequested);
    }

    [Fact]
    public void Compile_OfAnAbandonedModel_ThrowsOperationCanceled()
    {
        using var abandon = new CancellationTokenSource();
        using var model = Model(new TokenRecordingDevice(Kit.Device), abandon.Token);
        abandon.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => model.CompileComponent("model", cancellationToken: TestContext.Current.CancellationToken));
    }

    [Fact]
    public void WithoutARequestToken_TheCompileUsesTheModelToken()
    {
        using var abandon = new CancellationTokenSource();
        var device = new TokenRecordingDevice(Kit.Device);
        using var model = Model(device, abandon.Token);
        using var compiled = model.CompileComponent("model", null, null, cancellationToken: CancellationToken.None);
        Assert.Equal(model.CancellationToken, Assert.Single(device.Tokens));
    }

    /// <summary>Runs as <paramref name="inner"/> and records the cancellation token of every segment compile.</summary>
    private sealed class TokenRecordingDevice(IComputeDevice inner) : IComputeDevice
    {
        public List<CancellationToken> Tokens { get; } = [];

        public Action? BeforeCompile { get; set; }

        /// <inheritdoc/>
        public DeviceInfo Info => inner.Info;

        /// <inheritdoc/>
        public long AvailableMemory => inner.AvailableMemory;

        /// <inheritdoc/>
        public OpSupport Supports(Node node) => inner.Supports(node);

        /// <inheritdoc/>
        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
        {
            BeforeCompile?.Invoke();
            Tokens.Add(options.CancellationToken);
            return inner.Compile(segment, options);
        }

        /// <inheritdoc/>
        public void Dispose()
        {
        }
    }
}
