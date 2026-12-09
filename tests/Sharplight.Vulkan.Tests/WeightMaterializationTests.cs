using Sharplight.Models;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="WeightMaterialization"/> without a device: a weight the lowering computes from a lazily derived model weight keeps that
/// weight's data until its own upload (#2550).
/// </summary>
public sealed class WeightMaterializationTests
{
    /// <summary>
    /// The copy loop uploads a derived model weight before the background threads produced the split weight computed from it (they are
    /// held back here; in a real load the kernel compilation takes their CPU time): the model weight is still produced once, and released
    /// after the split weight's upload.
    /// </summary>
    [Fact]
    public void AWeightComputedFromADerivedWeightReadsItBeforeItsRelease()
    {
        const int Bytes = 64;
        int produced = 0;
        int copyThread = Environment.CurrentManagedThreadId;
        using var originalUploaded = new ManualResetEventSlim();
        var original = WeightInfo.Derived("w", DataType.F32, new Shape(Bytes / 4), () =>
        {
            Interlocked.Increment(ref produced);
            return new byte[Bytes];
        });
        var split = new WeightInfo
        {
            Name = "w:split",
            Type = DataType.F32,
            Shape = new Shape(Bytes / 4),
            Source = new TransientWeightSource(Bytes, () =>
            {
                if (Environment.CurrentManagedThreadId != copyThread)
                {
                    originalUploaded.Wait(TestContext.Current.CancellationToken);
                }

                var bytes = new byte[Bytes];
                original.Source.Read(0, bytes);
                return bytes;
            }, original.Source),
        };
        List<BufferDecl> weights =
        [
            new() { Id = 0, Kind = BufferKind.Weight, Name = original.Name, Bytes = Bytes, Weight = original },
            new() { Id = 1, Kind = BufferKind.Weight, Name = split.Name, Bytes = Bytes, Weight = split },
        ];

        var materialized = WeightMaterialization.Start(weights, TestContext.Current.CancellationToken);
        var data = new byte[Bytes];
        try
        {
            original.Source.Read(0, data);
            materialized.Uploaded(weights[0]);
            originalUploaded.Set();
            split.Source.Read(0, data);
            materialized.Uploaded(weights[1]);
        }
        finally
        {
            originalUploaded.Set();
            materialized.Wait(TestContext.Current.CancellationToken);
        }

        Assert.Equal(1, produced);
        // Released after the last reader's upload: a read produces the weight again.
        original.Source.Read(0, data);
        Assert.Equal(2, produced);
    }
}
