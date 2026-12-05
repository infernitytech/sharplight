using System.Net;
using Sharplight.Package;
using Sharplight.Vision;

namespace Sharplight.Hub.Tests;

public sealed class PullerTests : IDisposable
{
    private const string RepositoryId = "owner/Model-GGUF";
    private const long PlentyOfSpace = 1L << 40;

    private readonly FakeHub _hub = new();
    private readonly TempDirectory _directory = new();
    private readonly HttpClient _http;
    private readonly ModelStore _store;
    private readonly List<(string Primary, string? Projector)> _conversions = [];

    public PullerTests()
    {
        var repository = _hub.Add(RepositoryId);
        repository.Architecture = "llama";
        repository
            .WithSize("Model-Q4_K_M.gguf", 20_000)
            .WithSize("Model-Q8_0.gguf", 40_000)
            .WithSize("mmproj-F16.gguf", 5_000)
            .With("README.md", "readme");
        _http = _hub.CreateClient();
        _store = new ModelStore(_directory.Path);
    }

    public void Dispose()
    {
        _http.Dispose();
        _hub.Dispose();
        _directory.Dispose();
    }

    [Fact]
    public async Task PullDownloadsConvertsRegistersAndDeletesSources()
    {
        var result = await CreatePuller().PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken);

        var manifest = result.Manifest;
        Assert.False(result.UpToDate);
        Assert.Equal(25_000, result.DownloadedBytes);
        Assert.Equal("Q4_K_M", manifest.Tag);
        Assert.Equal("llama", manifest.Architecture);
        Assert.Equal("model:q4_k_m", manifest.ShortName);
        Assert.Equal(["Model-Q4_K_M.gguf", "mmproj-F16.gguf"], manifest.SourceFiles.Select(file => file.Path));
        Assert.True(File.Exists(manifest.PackagePath));
        Assert.False(Directory.Exists(Path.Combine(manifest.Directory, ModelStore.SourceDirectoryName)));
        Assert.False(File.Exists(Path.Combine(manifest.Directory, ModelStore.PendingPackageFileName)));
        var (primary, projector) = Assert.Single(_conversions);
        Assert.EndsWith(Path.Combine("Model-GGUF", "Model-Q4_K_M.gguf"), primary, StringComparison.Ordinal);
        Assert.EndsWith("mmproj-F16.gguf", projector, StringComparison.Ordinal);
        Assert.Equal(manifest.Name, _store.Find("model")?.Name);
    }

    [Fact]
    public async Task PullLogsItsStagesThroughTheLogger()
    {
        var logger = new ListLogger();

        await CreatePuller().PullAsync(ModelReference.Parse(RepositoryId), new PullOptions { Logger = logger }, TestContext.Current.CancellationToken);

        Assert.StartsWith("Resolving owner/Model-GGUF", logger.Lines[0], StringComparison.Ordinal);
        Assert.Contains(logger.Lines, line => line.StartsWith("Converting to model.slm", StringComparison.Ordinal));
        Assert.StartsWith("Stored owner/Model-GGUF:Q4_K_M", logger.Lines[^1], StringComparison.Ordinal);
    }

    [Fact]
    public async Task PullPassesTheChatAudioTowerToTheConverter()
    {
        const string audioRepository = "openbmb/Omni-GGUF";
        _hub.Add(audioRepository).WithSize("Omni-Q4_K_M.gguf", 20_000).WithSize("audio/Omni-audio-F16.gguf", 3_000);
        string? seenAudio = null;
        var puller = CreatePuller(convert: (primary, _, audio, destination, _) =>
        {
            seenAudio = audio;
            return FakeConvert(primary, null, audio, destination, null);
        });

        var result = await puller.PullAsync(ModelReference.Parse(audioRepository), cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(["Omni-Q4_K_M.gguf", "audio/Omni-audio-F16.gguf"], result.Manifest.SourceFiles.Select(file => file.Path));
        Assert.EndsWith(Path.Combine("audio", "Omni-audio-F16.gguf"), seenAudio, StringComparison.Ordinal);
    }

    [Fact]
    public async Task KeepSourceKeepsDownloadedFiles()
    {
        var options = new PullOptions { KeepSource = true };

        var result = await CreatePuller().PullAsync(ModelReference.Parse(RepositoryId + ":Q8_0"), options, TestContext.Current.CancellationToken);

        Assert.True(result.Manifest.SourceKept);
        Assert.True(File.Exists(Path.Combine(result.Manifest.Directory, ModelStore.SourceDirectoryName, "Model-GGUF", "Model-Q8_0.gguf")));
    }

    [Fact]
    public async Task SecondPullAtSameCommitIsUpToDate()
    {
        var puller = CreatePuller();
        await puller.PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken);
        _hub.Requests.Clear();

        var again = await puller.PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken);

        Assert.True(again.UpToDate);
        Assert.Single(_conversions);
        Assert.DoesNotContain(_hub.Requests, request => request.RequestUri!.AbsolutePath.Contains("/resolve/", StringComparison.Ordinal));
    }

    [Fact]
    public async Task FailedConversionLeavesNothingRegisteredAndResumes()
    {
        var failing = CreatePuller(convert: (_, _, _, _, _) => throw new HubException("conversion failed (test)"));

        await Assert.ThrowsAsync<HubException>(() => failing.PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Empty(_store.List());
        _hub.Requests.Clear();
        var result = await CreatePuller().PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(0, result.DownloadedBytes);
        Assert.Equal(0, _hub.CountRequests(".gguf"));
        Assert.Single(_store.List());
    }

    [Fact]
    public async Task InterruptedDownloadIsNotRegisteredAndResumesFromPartialFile()
    {
        _hub.Intercept = request => request.RequestUri!.AbsolutePath.EndsWith("mmproj-F16.gguf", StringComparison.Ordinal)
            ? new HttpResponseMessage(HttpStatusCode.Forbidden)
            : null;
        await Assert.ThrowsAsync<HubException>(() => CreatePuller().PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken));
        Assert.Empty(_store.List());

        _hub.Intercept = null;
        var result = await CreatePuller().PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(5_000, result.DownloadedBytes);
        Assert.Single(_store.List());
    }

    [Fact]
    public async Task InsufficientDiskSpaceFailsBeforeDownloading()
    {
        var puller = CreatePuller(freeSpace: 10_000);

        var error = await Assert.ThrowsAsync<HubException>(() => puller.PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Contains("Not enough disk space", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, _hub.CountRequests(".gguf"));
    }

    [Fact]
    public async Task GatedRepositoryWithoutTokenFailsEarly()
    {
        _hub.Add("meta/Gated", gated: true).WithSize("m-Q8_0.gguf", 2000);

        var error = await Assert.ThrowsAsync<HubException>(() => CreatePuller().PullAsync(ModelReference.Parse("meta/Gated"), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Contains(HubClientOptions.TokenVariable, error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task PairedPackagesAreStoredBesideThePackageAndDroppedWhenARebuildHasNone()
    {
        var puller = CreatePuller(convert: (primary, projector, audio, destination, log) =>
        {
            var result = FakeConvert(primary, projector, audio, destination, log);
            var paired = new Dictionary<string, ConversionResult>();
            foreach (var role in new[] { AuxiliaryRoles.SpeechGenerator, AuxiliaryRoles.SpeechDecoder })
            {
                var path = ModelPackageImporter.PairedPackagePath(destination, role);
                File.WriteAllText(path, role);
                paired[role] = result with { PackagePath = path, PackageBytes = role.Length };
            }

            return result with { PairedPackages = paired };
        });

        var manifest = (await puller.PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken)).Manifest;

        var generator = Path.Combine(manifest.Directory, "model.speech-generator.slm");
        var decoder = Path.Combine(manifest.Directory, "model.speech-decoder.slm");
        Assert.Equal(AuxiliaryRoles.SpeechGenerator, File.ReadAllText(generator));
        Assert.Equal(AuxiliaryRoles.SpeechDecoder, File.ReadAllText(decoder));
        Assert.Equal(generator, ModelPackageImporter.PairedPackagePath(manifest.PackagePath, AuxiliaryRoles.SpeechGenerator));
        Assert.Equal(decoder, ModelPackageImporter.PairedPackagePath(manifest.PackagePath, AuxiliaryRoles.SpeechDecoder));
        Assert.Equal([ModelStore.ManifestFileName, "model.slm", "model.speech-decoder.slm", "model.speech-generator.slm"],
            Directory.GetFiles(manifest.Directory).Select(Path.GetFileName).Where(name => !name!.StartsWith('.')).Order(StringComparer.Ordinal));
        var stored = _store.Find("model")!;
        Assert.Equal(new Dictionary<string, string>
        {
            [AuxiliaryRoles.SpeechDecoder] = "model.speech-decoder.slm",
            [AuxiliaryRoles.SpeechGenerator] = "model.speech-generator.slm",
        }, stored.PairedPackages);
        Assert.Equal(new FileInfo(manifest.PackagePath).Length + new FileInfo(generator).Length + new FileInfo(decoder).Length, stored.PackageBytes);

        // A paired package deleted from the store makes the next pull rebuild the model.
        File.Delete(decoder);
        var rebuilt = await CreatePuller().PullAsync(ModelReference.Parse(RepositoryId), cancellationToken: TestContext.Current.CancellationToken);

        Assert.False(rebuilt.UpToDate);
        Assert.Empty(rebuilt.Manifest.PairedPackages);
        Assert.False(File.Exists(generator));
        Assert.Equal(new FileInfo(rebuilt.Manifest.PackagePath).Length, rebuilt.Manifest.PackageBytes);
    }

    [Fact]
    public async Task PulledQwen25OmniKeepsItsVoiceInTheStore()
    {
        var tiny = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-qwen2_5-omni-speech");
        Assert.SkipUnless(File.Exists(Path.Combine(tiny, "spk_dict.pt")) && File.Exists(Path.Combine(tiny, "model.safetensors")), $"{tiny} not present");
        var repository = _hub.Add("tiny/Omni");
        foreach (var file in Directory.GetFiles(tiny))
        {
            repository.With(Path.GetFileName(file), File.ReadAllBytes(file));
        }

        var manifest = (await CreatePuller(convert: null, useConverter: true).PullAsync(ModelReference.Parse("tiny/Omni"),
            cancellationToken: TestContext.Current.CancellationToken)).Manifest;

        Assert.Contains(manifest.SourceFiles, file => file.Path == "spk_dict.pt");
        var paired = TestHost.Loader.Importers.FindPairedModels(manifest.PackagePath);
        Assert.Equal(Path.Combine(manifest.Directory, "model.speech-generator.slm"), paired[AuxiliaryRoles.SpeechGenerator]);
        Assert.Equal(Path.Combine(manifest.Directory, "model.speech-decoder.slm"), paired[AuxiliaryRoles.SpeechDecoder]);
        Assert.Equal("qwen25_omni_talker", ModelPackage.Inspect(paired[AuxiliaryRoles.SpeechGenerator]).Definition.Architecture);
        Assert.Equal("qwen25_omni_token2wav", ModelPackage.Inspect(paired[AuxiliaryRoles.SpeechDecoder]).Definition.Architecture);
        Assert.Equal(2, manifest.PairedPackages.Count);
        Assert.Equal(manifest.PairedPackagePaths.Append(manifest.PackagePath).Sum(path => new FileInfo(path).Length), manifest.PackageBytes);
        Assert.False(Directory.Exists(Path.Combine(manifest.Directory, ModelStore.SourceDirectoryName)));
        Assert.Empty(Directory.GetFiles(manifest.Directory, "*.pending*"));
    }

    private ModelPuller CreatePuller(Func<string, string?, string?, string, Action<string>?, ConversionResult>? convert = null, long freeSpace = PlentyOfSpace,
        bool useConverter = false)
    {
        var options = _hub.Options();
        var hub = new HubClient(_http, options);
        var downloader = new FileDownloader(_http, options);
        if (useConverter)
        {
            return new ModelPuller(hub, downloader, _store, TestHost.Packages) { FreeSpace = _ => freeSpace };
        }

        return new ModelPuller(hub, downloader, _store, TestHost.Packages)
        {
            FreeSpace = _ => freeSpace,
            Converter = convert ?? FakeConvert,
        };
    }

    private ConversionResult FakeConvert(string primary, string? projector, string? audio, string destination, Action<string>? log)
    {
        Assert.True(File.Exists(primary));
        _conversions.Add((primary, projector));
        File.WriteAllText(destination, "package");
        return new ConversionResult(destination, "Model", "decoder", "gguf", 1, 1, 7, TimeSpan.Zero, TimeSpan.Zero, 0, 0, "qwen3");
    }
}
