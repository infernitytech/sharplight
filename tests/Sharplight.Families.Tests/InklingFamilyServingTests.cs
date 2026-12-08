using Sharplight.Cpu;
using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Inkling (<see cref="InklingFamilyCases"/>) and Inkling 2 checkpoints: the header-only checks agree with the import, and a converted package
/// gives the checkpoint's logits. Prompts decoded together by the continuous-batching engine are Sharplight Server's tests (#1947).
/// </summary>
public class InklingFamilyServingTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    /// <summary>The header-only checks (config / GGUF header) accept the tiny checkpoints that the importers load, and report the full vocabulary as their shape.</summary>
    [Fact]
    public void HeaderOnlyCheck_AgreesWithTheImport()
    {
        string hf = Path.Combine(Models, "hf/tiny-random-inkling");
        string gguf = Path.Combine(Models, "gguf/tiny-random-inkling-f32.gguf");
        Assert.SkipUnless(Directory.Exists(hf) && File.Exists(gguf), "tiny Inkling checkpoints not present");

        string config = File.ReadAllText(Path.Combine(hf, "config.json"));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(config)));
        Assert.Empty(HfSupport.Validate(config));

        var header = File.ReadAllBytes(gguf);
        var check = GgufSupport.Validate(GgufHeaderProbe.ReadMetadata(header), GgufHeaderProbe.ReadTensorTable(header)!);
        Assert.True(check.IsAccepted, string.Join(" ", check.Problems));

        foreach (string path in new[] { hf, gguf })
        {
            using var device = OpenDevice(vulkan: false);
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64 }, cancellationToken: TestContext.Current.CancellationToken));
            Assert.Equal(1024, model.Tokenizer.VocabSize);
        }
    }

    /// <summary>The header-only checks accept the tiny Inkling 2 checkpoints (release layout, Mini and Small) and their GGUFs that the importers load.</summary>
    [Theory]
    [InlineData("tiny-random-inkling2")]
    [InlineData("tiny-random-inkling2-small")]
    public void Inkling2_HeaderOnlyCheck_AgreesWithTheImport(string name)
    {
        string hf = Path.Combine(Models, "hf", name);
        string gguf = Path.Combine(Models, "gguf", name + "-f32.gguf");
        Assert.SkipUnless(Directory.Exists(hf) && File.Exists(gguf), "tiny Inkling 2 checkpoints not present");
        string config = File.ReadAllText(Path.Combine(hf, "config.json"));
        Assert.Equal(SupportLevel.Supported, HfSupport.GetArchitectureSupport(HfSupport.GetModelType(config)));
        Assert.Empty(HfSupport.Validate(config));

        var header = File.ReadAllBytes(gguf);
        var check = GgufSupport.Validate(GgufHeaderProbe.ReadMetadata(header), GgufHeaderProbe.ReadTensorTable(header)!);
        Assert.True(check.IsAccepted, string.Join(" ", check.Problems));

        // The GGUF's tokenizer has the unpadded vocabulary (llama.cpp requires it); the checkpoint's tokenizer.json has 1024 entries.
        int[] vocabularies = [1024, 1000];
        string[] paths = [hf, gguf];
        for (int i = 0; i < paths.Length; i++)
        {
            using var device = OpenDevice(vulkan: false);
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = paths[i], Devices = [new DeviceSlot { Device = device }], ContextLength = 64 }, cancellationToken: TestContext.Current.CancellationToken));
            Assert.Equal(vocabularies[i], model.Tokenizer.VocabSize);
        }
    }

    /// <summary>Inkling 2 stored as an <c>.slm</c> package (converted once) gives the checkpoint's prompt logits bit for bit.</summary>
    [Fact]
    public void Inkling2_Package_GivesTheCheckpointsLogits()
    {
        string hf = Path.Combine(Models, "hf/tiny-random-inkling2");
        Assert.SkipUnless(Directory.Exists(hf), "tiny Inkling 2 checkpoint not present");
        string folder = Path.Combine(Path.GetTempPath(), "families-tests");
        Directory.CreateDirectory(folder);
        string package = Path.Combine(folder, $"inkling2-{Guid.NewGuid():N}.slm");
        try
        {
            TestHost.Packages.Convert(hf, package, cancellationToken: TestContext.Current.CancellationToken);
            int[] prompt = [.. Enumerable.Range(0, 40).Select(i => 10 + (i * 37 % 900))];
            float[] Logits(string path)
            {
                using var device = OpenDevice(vulkan: false);
                using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = 64 }));
                using var session = model.CreateSession(WellKnown.DecodeGraph);
                return session.Process(prompt);
            }

            Assert.Equal(Logits(hf), Logits(package));
        }
        finally
        {
            File.Delete(package);
        }
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        var p = new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, "Vulkan is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, "no Vulkan device");
        return p.OpenDevice(dev!);
    }
}
