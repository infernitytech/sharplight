using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// Packages rebuilt from their stored weights and metadata (#654): the build record (BILD), the rebuilt graphs against the graphs built from
/// the source, KV cache type and context overrides at load, and the packages that cannot be rebuilt.
/// </summary>
public class PackageRebuildTests
{
    private static readonly Lazy<IComputeDevice> s_cpu = new(OpenCpuDevice);
    private static string GgufDir => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf");
    private static string TinyQwen3 => Path.Combine(GgufDir, "tiny-random-qwen3-dspark-target-f32.gguf");
    private static string TinyGemma3Vl => Path.Combine(GgufDir, "tiny-random-gemma3-vl-f32.gguf");
    private static string TinyGemma3Mmproj => Path.Combine(GgufDir, "mmproj-tiny-random-gemma3-vl-f32.gguf");
    private static readonly int[] s_prompt = [1, 17, 42, 99, 7, 3, 250, 12];

    [Fact]
    public void Converted_packages_store_their_build_record()
    {
        Assert.SkipUnless(File.Exists(TinyQwen3), $"{TinyQwen3} not present");
        using var tmp = new TempDir();
        string package = tmp.File("qwen3.slm");
        TestHost.Packages.Convert(TinyQwen3, package, new ConversionOptions { KvCacheType = DataType.Q8_0, ContextLength = 256 }, cancellationToken: TestContext.Current.CancellationToken);

        var record = ModelPackage.Inspect(package).Definition.BuildRecord;
        Assert.NotNull(record);
        Assert.Contains("BILD", ModelPackage.Inspect(package).Sections.Select(s => s.Kind));
        Assert.True(record.IsRebuildable);
        Assert.Equal(ModelBuildRecord.CurrentBuilderRevision, record.BuilderRevision);
        Assert.Equal(ModelBuildRecord.CurrentEngineVersion, record.EngineVersion);
        Assert.Equal(DataType.Q8_0, record.KvCacheType);
        Assert.Equal(256, record.ContextLength);
        var primary = Assert.Single(record.Sources);
        Assert.Equal("", primary.Role);
        Assert.Equal("gguf", primary.Format);
        Assert.Null(primary.Metadata);
        Assert.Contains("token_embedding.weight", primary.Weights.Keys);
        Assert.All(primary.Weights, w => Assert.Equal(w.Key, w.Value));
    }

    /// <summary>The graphs rebuilt from a package equal the ones built from the GGUF, and give the same logits.</summary>
    [Fact]
    public void Rebuilt_graphs_equal_the_source_build_and_give_the_same_logits()
    {
        Assert.SkipUnless(File.Exists(TinyQwen3), $"{TinyQwen3} not present");
        using var tmp = new TempDir();
        string package = tmp.File("qwen3.slm");
        TestHost.Packages.Convert(TinyQwen3, package, cancellationToken: TestContext.Current.CancellationToken);

        var fromSource = TestHost.Loader.Build(TestHost.Loader.Open(TinyQwen3));
        var rebuilt = TestHost.Loader.Build(TestHost.Loader.Open(package), new AdapterOptions { PackageGraphs = PackageGraphs.Rebuild });
        try
        {
            Assert.NotNull(rebuilt.BuildRecord);
            Assert.Equal(fromSource.Graphs.Keys.Order(StringComparer.Ordinal), rebuilt.Graphs.Keys.Order(StringComparer.Ordinal));
            foreach (var (name, graph) in fromSource.Graphs)
            {
                AssertSameGraph(graph, rebuilt.Graphs[name], name);
            }

            Assert.Equal(fromSource.States.Select(s => s.ToString()), rebuilt.States.Select(s => s.ToString()));
        }
        finally
        {
            DisposeAll(fromSource);
            DisposeAll(rebuilt);
        }

        float[] expected = Logits(TinyQwen3, new LlmLoadOptions());
        float[] actual = Logits(package, new LlmLoadOptions { Adapter = { PackageGraphs = PackageGraphs.Rebuild } });
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void A_requested_kv_cache_type_rebuilds_the_package()
    {
        Assert.SkipUnless(File.Exists(TinyQwen3), $"{TinyQwen3} not present");
        using var tmp = new TempDir();
        string package = tmp.File("qwen3.slm");
        TestHost.Packages.Convert(TinyQwen3, package, cancellationToken: TestContext.Current.CancellationToken);
        var log = new List<string>();

        using (var model = Load(package, new LlmLoadOptions { KvCacheType = DataType.F32, Log = log.Add }))
        {
            Assert.All(KvCaches(model.Definition), s => Assert.Equal(DataType.F32, s.Type));
            Assert.Contains(log, l => l.Contains("rebuilt", StringComparison.Ordinal) && l.Contains("f32", StringComparison.Ordinal));
            Assert.Equal(Logits(TinyQwen3, new LlmLoadOptions { KvCacheType = DataType.F32 }), Logits(model));
        }

        // q8_0 cannot hold rows of 16 values (head size 16): every cache would stay f16 anyway, so nothing is rebuilt.
        log.Clear();
        using (var model = Load(package, new LlmLoadOptions { KvCacheType = DataType.Q8_0, Log = log.Add }))
        {
            Assert.All(KvCaches(model.Definition), s => Assert.Equal(DataType.F16, s.Type));
            Assert.DoesNotContain(log, l => l.Contains("rebuilt", StringComparison.Ordinal));
        }

        // f16 (every front end's default) keeps a package's smaller caches under Auto, and is honoured under Rebuild.
        string f32Package = tmp.File("qwen3-f32.slm");
        TestHost.Packages.Convert(TinyQwen3, f32Package, new ConversionOptions { KvCacheType = DataType.F32 }, cancellationToken: TestContext.Current.CancellationToken);
        log.Clear();
        using (var model = Load(f32Package, new LlmLoadOptions { KvCacheType = DataType.F16, Log = log.Add }))
        {
            Assert.All(KvCaches(model.Definition), s => Assert.Equal(DataType.F32, s.Type));
            Assert.Contains(log, l => l.Contains("keeping the package's f32", StringComparison.Ordinal));
        }

        using (var model = Load(f32Package, new LlmLoadOptions { KvCacheType = DataType.F16, Adapter = { PackageGraphs = PackageGraphs.Rebuild } }))
        {
            Assert.All(KvCaches(model.Definition), s => Assert.Equal(DataType.F16, s.Type));
        }

        // Without an explicit type, the package keeps the type it was built with.
        using (var model = Load(package, new LlmLoadOptions()))
        {
            Assert.All(KvCaches(model.Definition), s => Assert.Equal(DataType.F16, s.Type));
        }

        // Stored graphs on request: the type is not honoured, and the log says so.
        log.Clear();
        using (var model = Load(package, new LlmLoadOptions { KvCacheType = DataType.F32, Log = log.Add, Adapter = { PackageGraphs = PackageGraphs.Stored } }))
        {
            Assert.All(KvCaches(model.Definition), s => Assert.Equal(DataType.F16, s.Type));
            Assert.Contains(log, l => l.Contains("not honoured", StringComparison.Ordinal) && l.Contains("f32", StringComparison.Ordinal));
        }
    }

    [Fact]
    public void The_rebuild_command_writes_a_package_with_the_new_graphs()
    {
        Assert.SkipUnless(File.Exists(TinyQwen3), $"{TinyQwen3} not present");
        using var tmp = new TempDir();
        string package = tmp.File("qwen3.slm");
        string rebuilt = tmp.File("qwen3-q8.slm");
        TestHost.Packages.Convert(TinyQwen3, package, cancellationToken: TestContext.Current.CancellationToken);
        var result = TestHost.Packages.Rebuild(package, rebuilt, new PackageBuildOptions { KvCacheType = DataType.F32 }, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(rebuilt, result.PackagePath);
        var definition = ModelPackage.Inspect(rebuilt).Definition;
        Assert.All(definition.States.Where(s => s.Kind is StateKind.KeyCache or StateKind.ValueCache), s => Assert.Equal(DataType.F32, s.Type));
        Assert.Equal(DataType.F32, definition.BuildRecord!.KvCacheType);
        Assert.Equal(Logits(TinyQwen3, new LlmLoadOptions { KvCacheType = DataType.F32 }), Logits(rebuilt, new LlmLoadOptions()));
    }

    /// <summary>A vision model converted with its mmproj: the record keeps both sources, and the rebuild has the tower again.</summary>
    [Fact]
    public void Packages_with_auxiliary_sources_rebuild_with_them()
    {
        Assert.SkipUnless(File.Exists(TinyGemma3Vl) && File.Exists(TinyGemma3Mmproj), "tiny Gemma 3 VL GGUFs not present");
        using var tmp = new TempDir();
        string package = tmp.File("gemma3-vl.slm");
        TestHost.Packages.Convert(TinyGemma3Vl, package, auxiliary: [new(AuxiliaryRoles.Mmproj, TinyGemma3Mmproj)], cancellationToken: TestContext.Current.CancellationToken);

        var record = ModelPackage.Inspect(package).Definition.BuildRecord!;
        Assert.Equal(["", AuxiliaryRoles.Mmproj], record.Sources.Select(s => s.Role));
        Assert.NotNull(record.Sources[1].Metadata);

        var fromSource = TestHost.Loader.Build(TestHost.Loader.Open(TinyGemma3Vl, [new(AuxiliaryRoles.Mmproj, TinyGemma3Mmproj)]));
        var rebuilt = TestHost.Loader.Build(TestHost.Loader.Open(package), new AdapterOptions { PackageGraphs = PackageGraphs.Rebuild });
        try
        {
            Assert.Contains(WellKnown.VisionEncodeGraph, rebuilt.Graphs.Keys);
            Assert.Equal(fromSource.Graphs.Keys.Order(StringComparer.Ordinal), rebuilt.Graphs.Keys.Order(StringComparer.Ordinal));
            foreach (var (name, graph) in fromSource.Graphs)
            {
                AssertSameGraph(graph, rebuilt.Graphs[name], name);
            }
        }
        finally
        {
            DisposeAll(fromSource);
            DisposeAll(rebuilt);
        }
    }

    /// <summary>Packages written before build records existed rebuild from their primary source; a lost tower is an error, not a silent change.</summary>
    [Fact]
    public void Packages_without_a_record_rebuild_from_their_primary_source_only()
    {
        Assert.SkipUnless(File.Exists(TinyQwen3) && File.Exists(TinyGemma3Vl) && File.Exists(TinyGemma3Mmproj), "tiny GGUFs not present");
        using var tmp = new TempDir();
        string plain = tmp.File("qwen3-legacy.slm");
        string vision = tmp.File("gemma3-vl-legacy.slm");
        SaveWithoutRecord(TestHost.Loader.Open(TinyQwen3), plain);
        SaveWithoutRecord(TestHost.Loader.Open(TinyGemma3Vl, [new(AuxiliaryRoles.Mmproj, TinyGemma3Mmproj)]), vision);
        Assert.Null(ModelPackage.Inspect(plain).Definition.BuildRecord);

        Assert.Equal(Logits(TinyQwen3, new LlmLoadOptions { KvCacheType = DataType.F32 }), Logits(plain, new LlmLoadOptions { KvCacheType = DataType.F32 }));

        var e = Assert.Throws<NotSupportedException>(() => TestHost.Loader.Build(TestHost.Loader.Open(vision), new AdapterOptions { PackageGraphs = PackageGraphs.Rebuild }));
        Assert.Contains(WellKnown.VisionEncodeGraph, e.Message, StringComparison.Ordinal);
        Assert.Contains("no build record", e.Message, StringComparison.Ordinal);
        var kv = Assert.Throws<NotSupportedException>(() => TestHost.Loader.Build(TestHost.Loader.Open(vision),
            new AdapterOptions { KvCacheType = DataType.F32, RequireKvCacheType = true }));
        Assert.Contains("f32", kv.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Older_builder_revisions_are_rebuilt_under_auto()
    {
        Assert.SkipUnless(File.Exists(TinyQwen3), $"{TinyQwen3} not present");
        using var tmp = new TempDir();
        string package = tmp.File("qwen3-old.slm");
        var built = TestHost.Loader.Build(TestHost.Loader.Open(TinyQwen3));
        try
        {
            var record = built.BuildRecord!;
            var old = new ModelBuildRecord
            {
                EngineVersion = "0.4.0",
                BuilderRevision = ModelBuildRecord.CurrentBuilderRevision - 1,
                Sources = record.Sources,
                KvCacheType = record.KvCacheType,
                ContextLength = record.ContextLength,
                RecurrentStateType = record.RecurrentStateType,
            };
            ModelPackage.Save(package, BuildRecording.Copy(built, built.OwnedResources, old), [], cancellationToken: TestContext.Current.CancellationToken);
        }
        finally
        {
            DisposeAll(built);
        }

        var log = new List<string>();
        var loaded = TestHost.Loader.Build(TestHost.Loader.Open(package), new AdapterOptions(), log.Add);
        try
        {
            Assert.Equal(ModelBuildRecord.CurrentBuilderRevision, loaded.BuildRecord!.BuilderRevision);
            Assert.Contains(log, l => l.Contains("builder revision", StringComparison.Ordinal));
        }
        finally
        {
            DisposeAll(loaded);
        }

        var stored = TestHost.Loader.Build(TestHost.Loader.Open(package), new AdapterOptions { PackageGraphs = PackageGraphs.Stored });
        try
        {
            Assert.Equal(ModelBuildRecord.CurrentBuilderRevision - 1, stored.BuildRecord!.BuilderRevision);
        }
        finally
        {
            DisposeAll(stored);
        }
    }

    [Fact]
    public void Onnx_packages_are_not_rebuildable()
    {
        string onnx = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "onnx", "mobilenetv2-12.onnx");
        Assert.SkipUnless(File.Exists(onnx), $"{onnx} not present");
        using var tmp = new TempDir();
        string package = tmp.File("mobilenetv2.slm");
        TestHost.Packages.Convert(onnx, package, cancellationToken: TestContext.Current.CancellationToken);

        var record = ModelPackage.Inspect(package).Definition.BuildRecord;
        Assert.NotNull(record);
        Assert.False(record.IsRebuildable);
        Assert.Contains("onnx", record.NotRebuildableReason, StringComparison.OrdinalIgnoreCase);
        var e = Assert.Throws<NotSupportedException>(() => TestHost.Loader.Build(TestHost.Loader.Open(package), new AdapterOptions { PackageGraphs = PackageGraphs.Rebuild }));
        Assert.Contains("cannot be rebuilt", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Build_records_round_trip()
    {
        var record = new ModelBuildRecord
        {
            EngineVersion = "1.2.3-test",
            BuilderRevision = 7,
            KvCacheType = DataType.Q4_0,
            ContextLength = 4096,
            RecurrentStateType = DataType.BF16,
            IncludeAuxiliaryGraphs = false,
            EmbeddingPooling = "mean",
            EmbeddingNormalize = false,
            Dimensions = new Dictionary<string, long> { ["height"] = 512, ["width"] = 768 },
            Sources =
            [
                new ModelBuildSource { Role = "", Format = "gguf", Architecture = "llama", Weights = new Dictionary<string, string> { ["a"] = "a", ["b"] = "x.b" }, MissingWeights = ["c"] },
                new ModelBuildSource
                {
                    Role = "mmproj", Format = "gguf", Architecture = "llama", Metadata = new Dictionary<string, object> { ["k"] = 3, ["s"] = "v" },
                    Attachments = new Dictionary<string, string> { ["t"] = "u/t" },
                },
            ],
        };
        var stream = new MemoryStream();
        using (var w = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            BuildRecordCodec.Write(w, record);
        }

        stream.Position = 0;
        var read = BuildRecordCodec.Read(new BinaryReader(stream))!;
        Assert.Equal(record.EngineVersion, read.EngineVersion);
        Assert.Equal(7, read.BuilderRevision);
        Assert.Equal(DataType.Q4_0, read.KvCacheType);
        Assert.Equal(4096, read.ContextLength);
        Assert.Equal(DataType.BF16, read.RecurrentStateType);
        Assert.False(read.IncludeAuxiliaryGraphs);
        Assert.Equal("mean", read.EmbeddingPooling);
        Assert.False(read.EmbeddingNormalize);
        Assert.Equal(768, read.Dimensions["width"]);
        Assert.Equal("x.b", read.Sources[0].Weights["b"]);
        Assert.Equal("a", read.Sources[0].Weights["a"]);
        Assert.Equal(["c"], read.Sources[0].MissingWeights);
        Assert.Null(read.Sources[0].Metadata);
        Assert.Equal("v", read.Sources[1].Metadata!["s"]);
        Assert.Equal("u/t", read.Sources[1].Attachments["t"]);

        Assert.Null(read.ConvWindowType);
        Assert.Equal(BuildRecordCodec.Layout, BitConverter.ToInt32(stream.GetBuffer(), 0));

        // A convolution window type of its own (#2415) is written as layout 2 and read back.
        var windowed = new MemoryStream();
        using (var w = new BinaryWriter(windowed, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            BuildRecordCodec.Write(w, new ModelBuildRecord { RecurrentStateType = DataType.F32, ConvWindowType = DataType.BF16, Sources = record.Sources });
        }

        Assert.Equal(BuildRecordCodec.WindowLayout, BitConverter.ToInt32(windowed.GetBuffer(), 0));
        windowed.Position = 0;
        var readWindow = BuildRecordCodec.Read(new BinaryReader(windowed))!;
        Assert.Equal(DataType.F32, readWindow.RecurrentStateType);
        Assert.Equal(DataType.BF16, readWindow.ConvWindowType);
        Assert.Equal("x.b", readWindow.Sources[0].Weights["b"]);
        Assert.Equal(DataType.BF16, readWindow.ToAdapterOptions().ConvWindowType);

        // A newer layout is ignored, not misread.
        var newer = new MemoryStream();
        new BinaryWriter(newer).Write(BuildRecordCodec.WindowLayout + 1);
        newer.Position = 0;
        Assert.Null(BuildRecordCodec.Read(new BinaryReader(newer)));
    }

    private static void SaveWithoutRecord(ModelSourceSet sources, string path)
    {
        var built = TestHost.Loader.Build(sources);
        try
        {
            ModelPackage.Save(path, BuildRecording.Copy(built, built.OwnedResources, null), []);
        }
        finally
        {
            DisposeAll(built);
        }
    }

    private static void AssertSameGraph(ComputeGraph expected, ComputeGraph actual, string name)
    {
        Assert.Equal(expected.Nodes.Select(n => $"{n.Op.Name} {n.Attributes} @{n.Group}"), actual.Nodes.Select(n => $"{n.Op.Name} {n.Attributes} @{n.Group}"));
        Assert.Equal(expected.Nodes.Select(n => string.Join(";", n.Outputs.Select(o => $"{o.Type}{o.Shape}"))),
            actual.Nodes.Select(n => string.Join(";", n.Outputs.Select(o => $"{o.Type}{o.Shape}"))));
        Assert.Equal(expected.Weights.Select(w => w.Weight!.Name).Order(StringComparer.Ordinal), actual.Weights.Select(w => w.Weight!.Name).Order(StringComparer.Ordinal));
        Assert.True(expected.Outputs.Keys.Order(StringComparer.Ordinal).SequenceEqual(actual.Outputs.Keys.Order(StringComparer.Ordinal)), $"{name}: outputs differ");
    }

    private static IEnumerable<StateDefinition> KvCaches(ModelDefinition definition)
        => definition.States.Where(s => s.Kind is StateKind.KeyCache or StateKind.ValueCache);

    private static LlmModel Load(string path, LlmLoadOptions options)
    {
        options.ModelPath = path;
        options.Devices = [new DeviceSlot { Device = s_cpu.Value }];
        options.ContextLength = 64;
        options.MaxBatchTokens = 16;
        return new LlmModel(TaskModel.Load(TestHost.Loader, options));
    }

    private static float[] Logits(string path, LlmLoadOptions options)
    {
        using var model = Load(path, options);
        return Logits(model);
    }

    private static float[] Logits(LlmModel model)
    {
        using var session = model.CreateSession();
        return session.Process(s_prompt);
    }

    private static void DisposeAll(ModelDefinition definition)
    {
        foreach (var resource in definition.OwnedResources.Distinct())
        {
            resource.Dispose();
        }
    }

    private static IComputeDevice OpenCpuDevice()
    {
        var provider = new CpuProvider();
        return provider.OpenDevice(provider.GetDevices()[0]);
    }
}
