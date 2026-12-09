using System.Globalization;
using Sharplight.Cuda;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// What a task client's footprint counts per graph (<see cref="GraphFootprint"/>, #2512: the graph's estimate with its split partial buffers,
/// <see cref="PlacementPlanner.SplitPartialBytes"/>, in place of the pool granule, which the footprint counts once) against everything but the
/// weights the GPU lowering allocates for the graph (<see cref="CompileOnlySegment.Buffers"/> of the RTX 4090 CUDA profile; no GPU needed): the
/// arena, the split-K and attention partials, inputs and outputs. The graphs are those each part of the rule was measured on: whisper-tiny's
/// decoder (33 MiB of split partials beside a 27 MiB arena), the Qwen3-TTS codec decoder (an im2col matrix above fragmented values,
/// <c>ActivationLiveness.ScratchValueTenths</c>) and OneFormer swin-large (the most split partials measured, 95 MiB). One graph of the 76
/// measured is over its part (docs/benchmarks/2512.md): the tiny Wan 2.2 TI2V VAE's next-chunk decoder, by 21 MiB, which the granule the
/// footprint counts once covers.
/// </summary>
/// <remarks>Models under <c>~/models</c> (skipped when absent).</remarks>
public sealed class GraphFootprintPartTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    [Theory]
    [InlineData("speech-recognition", "hf/whisper-tiny", "decoder", "decode")]
    [InlineData("speech-recognition", "hf/whisper-tiny", "decoder", "align")]
    [InlineData("speech-synthesis", "tts/Qwen3-TTS-12Hz-0.6B-CustomVoice", "codec-decoder", "audio_decode")]
    [InlineData("image-segmentation-semantic", "vision/oneformer-ade20k-swin-large", "vision-encoder", "segment_semantic")]
    public void PartCoversTheCompilation(string kind, string model, string role, string graph)
    {
        string path = Path.Combine(Models, model);
        Assert.SkipUnless(Directory.Exists(path) && Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories).Any(), $"{path} not present.");
        Assert.SkipUnless(NvrtcTranslator.NvrtcVersion is not null, "NVRTC is not available.");
        IComputeDevice device;
        using (var cuda = new CudaProvider())
        {
            device = new CudaProfileDevice(cuda.CreateKnownProfile("rtx-4090"), new DeviceOptions());
        }

        using (device)
        {
            var options = TaskLoadOptions.ForKind(kind);
            options.ModelPath = path;
            options.Devices = [new DeviceSlot { Device = device }];
            options.DeviceReserveBytes = 0;
            using var loaded = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
            var resolved = loaded.ResolveComponent(role, graph, null);
            var estimate = loaded.EstimateComponent(role, graph);
            long split = PlacementPlanner.SplitPartialBytes(resolved, loaded.EstimateOptions(role, resolved));
            long part = estimate.StateBytes + estimate.ActivationBytes - PlacementPlanner.GranuleBytes + split;
            using var compiled = loaded.CompileComponent(role, graph, cancellationToken: TestContext.Current.CancellationToken);
            var buffers = compiled.Segments.OfType<CompileOnlySegment>().SelectMany(s => s.Buffers).Where(b => b.Kind != BufferKind.Weight).ToList();
            long held = buffers.Sum(b => b.Bytes);
            long partials = buffers.Where(b => b.Kind == BufferKind.Activations && b.Name != "activations").Sum(b => b.Bytes);
            string line = string.Create(CultureInfo.InvariantCulture,
                $"{model} {role}/{graph}: compilation without weights {held >> 20} MiB (split partials {partials >> 20}), part {part >> 20} MiB (split partials {split >> 20})");
            TestContext.Current.TestOutputHelper?.WriteLine(line);
            Assert.True(split >= partials, line);
            Assert.True(part >= held, line);
        }
    }
}
