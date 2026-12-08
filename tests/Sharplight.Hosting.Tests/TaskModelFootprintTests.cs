using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.ImageGeneration;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// Footprints of hosted task models (#2446): image generators are sized from the graphs their client prepares, linked model files count
/// their targets, and a loaded task model reports the device memory it holds as resident instead of the estimate.
/// </summary>
public sealed class TaskModelFootprintTests
{
    private static readonly string TinySd = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/sd/tiny-random-sd/diffusers");

    [Fact]
    public void LinkedFilesCountTheirTargets()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "symbolic links need a privilege on Windows");
        var folder = Directory.CreateTempSubdirectory("sl-footprint-");
        try
        {
            string target = Path.Combine(folder.FullName, "weights.bin");
            File.WriteAllBytes(target, new byte[3 << 20]);
            var linked = Directory.CreateDirectory(Path.Combine(folder.FullName, "linked"));
            string link = Path.Combine(linked.FullName, "model.bin");
            File.CreateSymbolicLink(link, target);
            File.CreateSymbolicLink(Path.Combine(linked.FullName, "dangling.bin"), Path.Combine(folder.FullName, "missing.bin"));

            Assert.Equal(3L << 20, FileFootprint.Bytes(link));
            Assert.Equal(3L << 20, FileFootprint.Bytes(linked.FullName));
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData(900, 1000, 500, 1000)]   // the pools allocated more than the compilations count (driver objects, graphs compiled outside the tally)
    [InlineData(900, 0, 500, 900)]       // a pool that does not report what it allocated
    [InlineData(0, 0, 500, 500)]         // nothing compiled at load: the estimate
    public void ResidentIsWhatTheLoadHolds(long compiled, long allocated, long estimate, long expected)
        => Assert.Equal(expected, TaskModelLoader.Resident(compiled, allocated, estimate));

    [Fact]
    public void ImageGeneratorsAreSizedFromThePreparedGraphs()
    {
        Assert.SkipUnless(Directory.Exists(TinySd), "tiny-random-sd missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        var options = TaskLoadOptions.ForKind(ModelKinds.ImageGeneration);
        options.ModelPath = TinySd;
        var token = TestContext.Current.CancellationToken;

        var one = TaskFootprint.FromGraphs(ModelKinds.ImageGeneration, options, null, services, 1, token);
        Assert.NotNull(one);
        Assert.True(one.Value.WeightBytes > 0 && one.Value.ActivationBytes > 0, one.Value.ToString());

        // The sum of the graphs the generator compiles at load, each with the component's default bounds.
        using var model = TaskModel.Load(services.GetRequiredService<ModelLoader>(), options, token);
        var graphs = LatentDiffusionGenerator.PreparedGraphs(model.Description).ToList();
        Assert.Contains((ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise), graphs);
        Assert.Contains((ModelComponentRoles.Vae, DiffusionGraphs.VaeDecode), graphs);
        Assert.Equal(graphs.Sum(g => model.EstimateComponent(g.Role, g.Graph).Total), one.Value.Total);

        // Activations once per client, the weights once.
        var two = TaskFootprint.FromGraphs(ModelKinds.ImageGeneration, options, null, services, 2, token)!.Value;
        Assert.Equal(one.Value.WeightBytes, two.WeightBytes);
        Assert.Equal(2 * one.Value.ActivationBytes, two.ActivationBytes);

        // Kinds without a graph estimate keep the file sizes.
        Assert.Null(TaskFootprint.FromGraphs(ModelKinds.SpeechRecognition, options, null, services, 1, token));
        Assert.Null(TaskFootprint.FromGraphs(null, options, null, services, 1, token));
    }

    [Fact]
    public void HostedImageGeneratorsUseTheGraphEstimate()
    {
        Assert.SkipUnless(Directory.Exists(TinySd), "tiny-random-sd missing");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        var settings = HostedModelSettings.Resolve(new HostedModelOptions
        {
            Name = "painter", Path = TinySd, Kind = HostedModelKind.TaskModel, Task = ModelKinds.ImageGeneration,
        });
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, services);
        var factory = new TaskModelLoaderFactory();
        var hosted = factory.EstimateFootprint(context, TestContext.Current.CancellationToken);
        var options = TaskLoadOptions.ForKind(ModelKinds.ImageGeneration);
        options.ModelPath = TinySd;
        var graphs = TaskFootprint.FromGraphs(ModelKinds.ImageGeneration, options, null, services, 1, TestContext.Current.CancellationToken);
        Assert.Equal(graphs, hosted);
    }

    [Fact]
    public void ALoadedImageGeneratorReportsWhatItHolds()
    {
        Assert.SkipUnless(Directory.Exists(TinySd), "tiny-random-sd missing");
        var provider = new Cuda.CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "no CUDA device");
        using var services = new ServiceCollection().AddSharplight().BuildServiceProvider();
        var device = provider.OpenDevice(provider.GetDevices()[0]);
        var options = TaskLoadOptions.ForKind(ModelKinds.ImageGeneration);
        options.ModelPath = TinySd;
        options.Devices = [new DeviceSlot { Device = device }];
        var loader = new TaskModelLoader(ModelKinds.ImageGeneration, options, [new ComputeDeviceMemoryDomain(device)], services);
        using var prepared = loader.Prepare(TestContext.Current.CancellationToken);
        long estimate = prepared.Requirements.Sum(r => r.Bytes);
        long before = device.GetMemoryInfo().UsedByUs;
        long held;
        using (var instance = Assert.IsType<TaskModelInstance>(prepared.Load(null, TestContext.Current.CancellationToken)))
        {
            long tracked = instance.Model.DeviceMemoryBytes;
            long allocated = device.GetMemoryInfo().UsedByUs - before;
            held = instance.ResidentBytes;
            TestContext.Current.SendDiagnosticMessage($"estimate {estimate >> 10} KiB, compilations {tracked >> 10} KiB, allocated {allocated >> 10} KiB, resident {held >> 10} KiB");
            Assert.True(tracked > 0, "the prepared graphs hold no device memory");
            Assert.Equal(Math.Max(tracked, allocated), held);
        }

        Assert.True(held != estimate, "the resident bytes are the estimate");
    }
}
