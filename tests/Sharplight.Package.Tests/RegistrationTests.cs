using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>The registration entry points (#1083): what each aggregate adds, self-sufficiency, and the errors that name a missing call.</summary>
public class RegistrationTests
{
    /// <summary>
    /// <c>AddSharplightImporters()</c> adds importers (and the adapters a format package owns, such as ONNX's graph adapter): none of the
    /// built-in architectures of Sharplight.Core and no task client factories.
    /// </summary>
    [Fact]
    public void Importers_AddNoArchitectures()
    {
        var services = new ServiceCollection().AddSharplightImporters();
        Assert.Contains(services, d => d.ServiceType == typeof(IModelImporter));
        Assert.DoesNotContain(services, d => (d.ServiceType == typeof(IModelAdapter) || d.ServiceType == typeof(ICompositeModelAdapter))
            && d.ImplementationType?.Assembly == typeof(ModelLoader).Assembly);
        Assert.DoesNotContain(services, d => d.ServiceType == typeof(ITaskClientFactory));
    }

    /// <summary>
    /// <c>AddSharplightArchitectures()</c> adds the built-in adapters (SeedVR2 and its <c>IVideoEnhancer</c> factory included, #1338) and no
    /// importers; each declaration is registered once.
    /// </summary>
    [Fact]
    public void Architectures_AddNoImporters()
    {
        var services = new ServiceCollection().AddSharplightArchitectures();
        Assert.Contains(services, d => d.ServiceType == typeof(IModelAdapter));
        Assert.Contains(services, d => d.ImplementationType == typeof(SeedVrAdapter));
        Assert.Contains(services, d => d.ImplementationType == typeof(SeedVrEnhancerFactory));
        Assert.DoesNotContain(services, d => d.ServiceType == typeof(IModelImporter));
        var auxiliary = services.Where(d => d.ServiceType == typeof(AuxiliaryArchitecture)).Select(d => d.ImplementationInstance).ToList();
        Assert.Equal(auxiliary.Count, auxiliary.Distinct().Count());
    }

    /// <summary>Switches of <c>AddSharplight(options =&gt; ...)</c> leave packages out; the core parts stay.</summary>
    [Fact]
    public void AddSharplight_LeavesOutSwitchedOffParts()
    {
        var services = new ServiceCollection().AddSharplight(o =>
        {
            o.Metal = false;
            o.Vulkan = false;
            o.Audio = false;
            o.Video = false;
        });
        Assert.DoesNotContain(services, d => d.ServiceType == typeof(IAudioDeviceProvider));
        Assert.Contains(services, d => d.ImplementationType == typeof(SeedVrAdapter));
        using var provider = services.BuildServiceProvider();
        Assert.Equal(["cpu"], provider.GetServices<IExecutionProvider>().Select(p => p.Name));
        Assert.Equal("WavAudioFileDecoder", provider.GetRequiredService<IAudioFileDecoder>().GetType().Name);
        Assert.NotNull(provider.GetRequiredService<ModelLoader>());
    }

    /// <summary>The defaults include the native audio services and the built-in architectures (SeedVR2 video enhancement included, #1338).</summary>
    [Fact]
    public void AddSharplight_DefaultsIncludeEverything()
    {
        var services = new ServiceCollection().AddSharplight();
        Assert.Contains(services, d => d.ServiceType == typeof(IAudioDeviceProvider));
        Assert.Contains(services, d => d.ImplementationType == typeof(SeedVrAdapter));
        Assert.Contains(services, d => d.ServiceType == typeof(IExecutionProvider));
    }

    /// <summary>Any single importer registration brings the model loader and the converter; no extra call is needed.</summary>
    [Fact]
    public void OneImporter_IsSelfSufficient()
    {
        using var provider = new ServiceCollection().AddGgufImporter().BuildServiceProvider();
        Assert.NotNull(provider.GetRequiredService<ModelLoader>());
        Assert.NotNull(provider.GetRequiredService<PackageTools>());
    }

    /// <summary>
    /// Load options that need other services are configured through the options builder of <see cref="TaskLoadOptions.NameFor{TClient}(object?)"/>,
    /// after the registration's own <c>configure</c>, for unkeyed and keyed clients.
    /// </summary>
    [Fact]
    public void NameFor_ConfiguresTheRegistrationsOptions()
    {
        var services = new ServiceCollection().AddCpuProvider();
        services.AddTextGenerator(o => o.ModelPath = "first.gguf");
        services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<ITextGenerator>())
            .Configure<ExecutionProviderCatalog>((o, providers) => o.ModelPath = o.ModelPath + "|" + providers.Providers.Count);
        services.AddTextEmbedder(serviceKey: "embed");
        services.AddOptions<TaskLoadOptions>(TaskLoadOptions.NameFor<Sharplight.Embeddings.ITextEmbedder>("embed")).Configure(o => o.ModelPath = "embed.gguf");
        using var provider = services.BuildServiceProvider();
        var monitor = provider.GetRequiredService<IOptionsMonitor<TaskLoadOptions>>();
        Assert.Equal("first.gguf|1", monitor.Get(TaskLoadOptions.NameFor<ITextGenerator>()).ModelPath);
        Assert.Equal("embed.gguf", monitor.Get(TaskLoadOptions.NameFor<Sharplight.Embeddings.ITextEmbedder>("embed")).ModelPath);
    }

    /// <summary>#1054: when no importer opens a file of a well-known format, the error names the registration that is missing.</summary>
    [Theory]
    [InlineData("model.slm", "services.AddPackageImporter()")]
    [InlineData("model.onnx", "services.AddOnnxImporter()")]
    [InlineData("model.safetensors", "services.AddHuggingFaceImporter()")]
    [InlineData("upscaler.pth", "services.AddSuperResolutionImporter()")]
    public void MissingImporter_IsNamed(string name, string registration)
    {
        using var dir = new TempDir();
        string path = dir.File(name);
        File.WriteAllBytes(path, [1, 2, 3, 4, 5, 6, 7, 8]);
        using var provider = new ServiceCollection().AddGgufImporter().BuildServiceProvider();
        var error = Assert.Throws<NotSupportedException>(() => provider.GetRequiredService<ModelImporterCatalog>().Open(path));
        Assert.Contains(registration, error.Message, StringComparison.Ordinal);
        Assert.Contains("Registered formats: gguf", error.Message, StringComparison.Ordinal);
    }

    /// <summary>A GGUF file without the GGUF importer is recognised by its magic, whatever its name.</summary>
    [Fact]
    public void MissingGgufImporter_IsNamedByMagic()
    {
        using var dir = new TempDir();
        string path = dir.File("weights.bin");
        File.WriteAllBytes(path, "GGUF\u0003\0\0\0"u8.ToArray());
        using var provider = new ServiceCollection().AddPackageImporter().BuildServiceProvider();
        var error = Assert.Throws<NotSupportedException>(() => provider.GetRequiredService<ModelImporterCatalog>().Open(path));
        Assert.Contains("services.AddGgufImporter()", error.Message, StringComparison.Ordinal);
    }

    /// <summary>#1054: checkpoint folders are recognised by their layout (diffusers' model_index.json before a plain config.json).</summary>
    [Theory]
    [InlineData("config.json", "services.AddHuggingFaceImporter()")]
    [InlineData("model_index.json", "services.AddDiffusersImporter()")]
    public void MissingFolderImporter_IsNamed(string marker, string registration)
    {
        using var dir = new TempDir();
        File.WriteAllText(dir.File(marker), "{}");
        using var provider = new ServiceCollection().AddGgufImporter().BuildServiceProvider();
        var error = Assert.Throws<NotSupportedException>(() => provider.GetRequiredService<ModelImporterCatalog>().Open(dir.Path));
        Assert.Contains(registration, error.Message, StringComparison.Ordinal);
    }

    /// <summary>A file of no well-known format keeps the plain message.</summary>
    [Fact]
    public void UnknownFormat_HasNoHint()
    {
        using var dir = new TempDir();
        string path = dir.File("notes.txt");
        File.WriteAllText(path, "hello");
        using var provider = new ServiceCollection().AddGgufImporter().BuildServiceProvider();
        var error = Assert.Throws<NotSupportedException>(() => provider.GetRequiredService<ModelImporterCatalog>().Open(path));
        Assert.StartsWith($"No registered importer can open '{path}'. Registered formats: gguf", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("register its importer", error.Message, StringComparison.Ordinal);
    }

    /// <summary>When the format's importer is registered but rejects the file, the message does not suggest registering it.</summary>
    [Fact]
    public void RegisteredImporter_IsNotSuggested()
    {
        using var dir = new TempDir();
        string path = dir.File("broken.gguf");
        File.WriteAllBytes(path, [1, 2, 3, 4, 5, 6, 7, 8]);
        using var provider = new ServiceCollection().AddGgufImporter().BuildServiceProvider();
        var error = Assert.Throws<NotSupportedException>(() => provider.GetRequiredService<ModelImporterCatalog>().Open(path));
        Assert.DoesNotContain("AddGgufImporter", error.Message, StringComparison.Ordinal);
    }
}
