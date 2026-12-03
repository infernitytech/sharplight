using Microsoft.Extensions.DependencyInjection;
using Sharplight.Import.Diffusers;
using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The diffusers importer reads PyTorch checkpoints with the container's <see cref="TorchCheckpointOptions"/> (#1122): a configured pickle limit
/// reaches its single-file <c>.ckpt</c> path.
/// </summary>
public sealed class DiffusersPickleLimitsTests
{
    // A PyTorch Lightning training checkpoint (pytorch_lightning callbacks and numpy scalars beside the state dict), not a diffusion model.
    private static readonly string s_checkpoint = Path.Combine(AppContext.BaseDirectory, "Data", "training.ckpt");

    [Fact]
    public void ConfiguredMaxPickleBytesRejectsACkpt()
    {
        string path = CopyCheckpoint();
        using var services = new ServiceCollection()
            .Configure<TorchCheckpointOptions>(o => o.MaxPickleBytes = 64)
            .AddDiffusersImporter()
            .BuildServiceProvider();
        var importer = services.GetServices<IModelImporter>().OfType<DiffusersImporter>().Single();

        var error = Assert.Throws<UnsafePickleException>(() => importer.Open(path));
        Assert.Contains("limit of 64", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void DefaultLimitsReadTheSameCkpt()
    {
        // Under the defaults the pickle is read (Lightning and numpy objects inert); the file is then refused as no diffusion model, not by a limit.
        string path = CopyCheckpoint();
        using var services = new ServiceCollection().AddDiffusersImporter().BuildServiceProvider();
        var importer = services.GetServices<IModelImporter>().OfType<DiffusersImporter>().Single();

        var error = Assert.ThrowsAny<Exception>(() => importer.Open(path));
        Assert.IsNotType<UnsafePickleException>(error);
    }

    private static string CopyCheckpoint()
    {
        string dir = Directory.CreateTempSubdirectory("diffusers-pickle-").FullName;
        string path = Path.Combine(dir, "model.ckpt");
        File.Copy(s_checkpoint, path);
        return path;
    }
}
