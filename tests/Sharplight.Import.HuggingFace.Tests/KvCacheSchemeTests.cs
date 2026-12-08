using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// A checkpoint's declared KV cache quantization (#1023): ModelOpt's <c>kv_cache_quant_algo</c> and compressed-tensors' <c>kv_cache_scheme</c>
/// become <see cref="CanonicalKeys.KvCacheQuantization"/>, and a build without a requested KV cache type then gives FP8 caches (as vLLM serves
/// such checkpoints with its FP8 cache): <c>f8e4m3</c> when the checkpoint's k / v scales are 1 (<see cref="CanonicalKeys.KvCacheUnitScales"/>,
/// #1956) or calibrated per-tensor scales (<see cref="CanonicalKeys.KvCacheKeyScales"/>, #1975), else <c>f8e4m3_b32</c>; a requested type wins.
/// </summary>
public sealed class KvCacheSchemeTests
{
    [Theory]
    [InlineData("""{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}}""", "fp8")]
    [InlineData("""{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}}}""", "fp8")]
    [InlineData("""{"quantization_config": {"quant_method": "compressed-tensors", "kv_cache_scheme": {"num_bits": 8, "type": "float", "strategy": "tensor"}}}""", "fp8")]
    [InlineData("""{"quantization_config": {"quant_method": "compressed-tensors", "kv_cache_scheme": {"num_bits": 8, "type": "int"}}}""", "int8")]
    [InlineData("""{"quantization_config": {"quant_method": "modelopt", "kv_cache_quant_algo": "NVFP4"}}""", "nvfp4")]
    [InlineData("""{"quantization_config": {"quant_method": "modelopt", "kv_cache_quant_algo": null}}""", null)]
    [InlineData("""{"quantization_config": {"quant_method": "compressed-tensors", "kv_cache_scheme": null}}""", null)]
    [InlineData("""{"quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}}""", null)]
    [InlineData("""{"text_config": {"quantization_config": {"quant_method": "modelopt", "kv_cache_quant_algo": "FP8"}}}""", "fp8")]
    [InlineData("{}", null)]
    public void ConfigDeclarations(string json, string? expected)
    {
        using var config = HfConfig.Parse(json, "");
        Assert.Equal(expected, HfKvCacheScheme.Declared(config, null));
    }

    /// <summary><c>hf_quant_config.json</c> (nvidia/Qwen3-8B-FP4's) wins over config.json.</summary>
    [Fact]
    public void ModelOptFile()
    {
        using var producer = JsonDocument.Parse("""
            {"producer": {"name": "modelopt", "version": "0.35.0"},
             "quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8", "group_size": 16, "exclude_modules": ["lm_head"]}}
            """);
        using var config = HfConfig.Parse("""{"quantization_config": {"quant_method": "modelopt", "kv_cache_quant_algo": "NVFP4"}}""", "");
        Assert.Equal("fp8", HfKvCacheScheme.Declared(config, producer.RootElement));
        using var none = JsonDocument.Parse("""{"quantization": {"quant_algo": "FP8", "kv_cache_quant_algo": null}}""");
        using var plain = HfConfig.Parse("{}", "");
        Assert.Null(HfKvCacheScheme.Declared(plain, none.RootElement));
    }

    /// <summary>Without the unit-scale record (other scales, or a package converted before #1956): block-scaled FP8.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(false)]
    public void DeclaredFp8GivesBlockScaledFp8Caches(bool? unitScales)
    {
        var log = new List<string>();
        var def = Build("fp8", new AdapterOptions(), log.Add, unitScales);
        Assert.All(KvCaches(def), s => Assert.Equal(DataType.F8E4M3_B32, s.Type));
        Assert.Equal(DataType.F8E4M3_B32, def.BuildRecord!.KvCacheType);
        Assert.Contains(log, l => l.Contains("declares an FP8 KV cache", StringComparison.Ordinal));
    }

    /// <summary>Unit k / v scales (nvidia/Qwen3-8B-FP4's): vLLM's FP8 cache, the E4M3 codes of the values (#1956).</summary>
    [Fact]
    public void DeclaredFp8WithUnitScalesGivesPerTensorFp8Caches()
    {
        var log = new List<string>();
        var def = Build("fp8", new AdapterOptions(), log.Add, unitScales: true);
        Assert.All(KvCaches(def), s => Assert.Equal(DataType.F8E4M3, s.Type));
        Assert.Equal(DataType.F8E4M3, def.BuildRecord!.KvCacheType);
        Assert.Contains(log, l => l.Contains("unit k / v scales", StringComparison.Ordinal));
    }

    /// <summary>
    /// Calibrated per-tensor scales (#1975, compressed-tensors' Gemma 4 E4B NVFP4 export): vLLM's FP8 cache with the checkpoint's scales,
    /// which every load sets on the layers' caches (<see cref="StateDefinition.KvScale"/>), also on the states the graphs read.
    /// </summary>
    [Fact]
    public void DeclaredFp8WithCalibratedScalesGivesScaledPerTensorFp8Caches()
    {
        var log = new List<string>();
        var def = Build("fp8", new AdapterOptions(), log.Add, unitScales: false, scales: ([0.0022f, 0.0017f], [0.0317f, 0.0327f]));
        Assert.All(KvCaches(def), s => Assert.Equal(DataType.F8E4M3, s.Type));
        Assert.Equal(DataType.F8E4M3, def.BuildRecord!.KvCacheType);
        Assert.Contains(log, l => l.Contains("calibrated per-tensor k / v scales", StringComparison.Ordinal));
        var byName = def.Graphs.Values.SelectMany(g => g.States).Select(v => v.State!).Concat(def.States).ToList();
        Assert.All(byName.Where(s => s.Name == "layers.0.k_cache"), s => Assert.Equal(0.0022f, s.KvScale));
        Assert.All(byName.Where(s => s.Name == "layers.1.k_cache"), s => Assert.Equal(0.0017f, s.KvScale));
        Assert.All(byName.Where(s => s.Name == "layers.0.v_cache"), s => Assert.Equal(0.0317f, s.KvScale));
        Assert.All(byName.Where(s => s.Name == "layers.1.v_cache"), s => Assert.Equal(0.0327f, s.KvScale));
        Assert.Contains(byName, s => s.Name == "layers.1.v_cache");
    }

    /// <summary>The recorded scales only apply to f8e4m3 caches: a requested f8e4m3_b32 (or f16) cache keeps scale 1.</summary>
    [Fact]
    public void CalibratedScalesLeaveOtherCacheTypesUnscaled()
    {
        var def = Build("fp8", new AdapterOptions { KvCacheType = DataType.F8E4M3_B32, RequireKvCacheType = true }, null, unitScales: false,
            scales: ([0.5f, 0.25f], [2f, 4f]));
        Assert.All(KvCaches(def), s => Assert.Equal(1f, s.KvScale));
    }

    /// <summary>
    /// The importer's record of the scales (#1975): one per layer and kind from <c>…layers.{i}.self_attn.k_scale</c> / <c>v_scale</c> (1 where a
    /// layer has none); per-head scales (compressed-tensors' <c>strategy: attn_head</c>, #1979) as their maximum; none for unit scales'
    /// checkpoints (they are <see cref="CanonicalKeys.KvCacheUnitScales"/>) or unusable scales.
    /// </summary>
    [Fact]
    public void ImporterRecordsPerLayerScales()
    {
        var dir = Directory.CreateTempSubdirectory("kvscales").FullName;
        try
        {
            string Write(string name, Action<SafetensorsWriter> add)
            {
                var w = new SafetensorsWriter();
                add(w);
                string path = Path.Combine(dir, name);
                w.Write(path);
                return path;
            }

            var calibrated = Write("a.safetensors", w => w
                .AddBF16("model.language_model.layers.0.self_attn.k_scale", [1], [0.5f])
                .AddBF16("model.language_model.layers.0.self_attn.v_scale", [1], [0.25f])
                .AddBF16("model.language_model.layers.2.self_attn.k_scale", [1], [2f])
                .AddBF16("model.vision_tower.encoder.layers.0.self_attn.k_scale", [1], [8f]));
            using (var file = Import.Safetensors.SafetensorsFile.Open(calibrated))
            {
                var (keys, values) = HfKvCacheScheme.PerLayerScales(file.Tensors)!.Value;
                Assert.Equal([0.5f, 1f, 2f], keys);
                Assert.Equal([0.25f, 1f, 1f], values);
                Assert.False(HfKvCacheScheme.UnitScales(file.Tensors));
            }

            var perHead = Write("b.safetensors", w => w
                .AddF32("model.layers.0.self_attn.k_scale", [2], [0.5f, 0.75f])
                .AddF32("model.layers.0.self_attn.v_scale", [2, 1], [0.125f, 0.0625f])
                .AddF32("model.layers.1.self_attn.k_scale", [1], [3f]));
            using (var file = Import.Safetensors.SafetensorsFile.Open(perHead))
            {
                var (keys, values) = HfKvCacheScheme.PerLayerScales(file.Tensors)!.Value;
                Assert.Equal([0.75f, 3f], keys);
                Assert.Equal([0.125f, 1f], values);
            }

            var unusableHead = Write("d.safetensors", w => w.AddF32("model.layers.0.self_attn.k_scale", [2], [0.5f, 0f]));
            using (var file = Import.Safetensors.SafetensorsFile.Open(unusableHead))
            {
                Assert.Null(HfKvCacheScheme.PerLayerScales(file.Tensors));
            }

            var none = Write("c.safetensors", w => w.AddF32("model.layers.0.mlp.weight", [1], [1f]));
            using (var file = Import.Safetensors.SafetensorsFile.Open(none))
            {
                Assert.Null(HfKvCacheScheme.PerLayerScales(file.Tensors));
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// Zero points of a symmetric attention / KV cache scheme (#2385, nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-attn_head:
    /// <c>self_attn.{q,k,v}_zero_point</c> F8_E4M3 [heads, 1, 1], all zero) are dropped with the scales; a nonzero one (an asymmetric
    /// scheme) is rejected.
    /// </summary>
    [Theory]
    [InlineData("F8_E4M3", new byte[] { 0x00, 0x80 }, true)]
    [InlineData("I8", new byte[] { 0, 0 }, true)]
    [InlineData("F8_E4M3", new byte[] { 0x00, 0x38 }, false)]
    [InlineData("I8", new byte[] { 0, 3 }, false)]
    public void AttentionZeroPoints(string dtype, byte[] zeroPoint, bool accepted)
    {
        const string Config = """
            {"quantization_config": {"quant_method": "compressed-tensors", "format": "dense", "config_groups": {"group_0": {"targets": ["LlamaAttention"],
             "input_activations": {"num_bits": 8, "type": "float", "strategy": "attn_head", "symmetric": true, "dynamic": false}, "weights": null}},
             "kv_cache_scheme": {"num_bits": 8, "type": "float", "strategy": "attn_head", "symmetric": true, "dynamic": false}}}
            """;
        var dir = Directory.CreateTempSubdirectory("kvzero").FullName;
        try
        {
            var w = new SafetensorsWriter()
                .AddBF16("model.layers.0.self_attn.k_proj.weight", [2, 2], [1f, 2f, 3f, 4f])
                .AddBF16("model.layers.0.self_attn.k_scale", [2, 1, 1], [0.5f, 0.25f])
                .AddBF16("model.layers.0.self_attn.v_scale", [2, 1, 1], [0.5f, 0.25f])
                .AddBF16("model.layers.0.self_attn.q_scale", [2, 1, 1], [0.5f, 0.25f])
                .Add("model.layers.0.self_attn.q_zero_point", dtype, [2, 1, 1], [0, 0])
                .Add("model.layers.0.self_attn.k_zero_point", dtype, [2, 1, 1], [0, 0])
                .Add("model.layers.0.self_attn.v_zero_point", dtype, [2, 1, 1], zeroPoint);
            string path = Path.Combine(dir, "model.safetensors");
            w.Write(path);
            using var config = HfConfig.Parse(Config, "");
            using var file = Import.Safetensors.SafetensorsFile.Open(path);
            if (accepted)
            {
                var resolved = HfQuantizedWeights.Resolve(config, file.Tensors);
                Assert.Equal(["model.layers.0.self_attn.k_proj.weight"], resolved.Keys);
            }
            else
            {
                var e = Assert.Throws<NotSupportedException>(() => HfQuantizedWeights.Resolve(config, file.Tensors));
                Assert.Contains("v_zero_point", e.Message, StringComparison.Ordinal);
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>A requested FP8 type is taken without the "as requested" note, whichever form the checkpoint's scales give.</summary>
    [Theory]
    [InlineData("f8e4m3_b32")]
    [InlineData("f8e4m3")]
    public void RequestedFp8TypeIsTaken(string requested)
    {
        var log = new List<string>();
        var def = Build("fp8", new AdapterOptions { KvCacheType = DataType.Get(requested), RequireKvCacheType = true }, log.Add, unitScales: true);
        Assert.All(KvCaches(def), s => Assert.Equal(DataType.Get(requested), s.Type));
        Assert.DoesNotContain(log, l => l.Contains("as requested", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("f16")]
    [InlineData("q8_0")]
    public void RequestedTypeWins(string requested)
    {
        var log = new List<string>();
        var def = Build("fp8", new AdapterOptions { KvCacheType = DataType.Get(requested), RequireKvCacheType = true }, log.Add);
        Assert.All(KvCaches(def), s => Assert.Equal(DataType.Get(requested), s.Type));
        Assert.Contains(log, l => l.Contains("as requested", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("nvfp4")]
    public void OtherDeclarationsKeepTheDefault(string? declared)
    {
        var def = Build(declared, new AdapterOptions(), null);
        Assert.All(KvCaches(def), s => Assert.Equal(DataType.F16, s.Type));
    }

    private const int Hidden = 64, Heads = 2, Kv = 1, D = 32, Ffn = 64, Vocab = 16, Layers = 2;

    private static ModelDefinition Build(string? declared, AdapterOptions options, Action<string>? log, bool? unitScales = null,
        (float[] Keys, float[] Values)? scales = null)
    {
        var md = new Dictionary<string, object>
        {
            ["decoder.layer_count"] = Layers, ["decoder.hidden_size"] = Hidden, ["decoder.ffn_hidden_size"] = Ffn,
            ["decoder.attention.head_count"] = Heads, ["decoder.attention.kv_head_count"] = Kv, ["decoder.attention.head_dim"] = D,
            ["decoder.rope.dim"] = D, ["decoder.context_length"] = 256,
        };
        if (declared is not null)
        {
            md[CanonicalKeys.KvCacheQuantization] = declared;
        }

        if (unitScales is { } unit)
        {
            md[CanonicalKeys.KvCacheUnitScales] = unit;
        }

        if (scales is { } s)
        {
            md[CanonicalKeys.KvCacheKeyScales] = s.Keys;
            md[CanonicalKeys.KvCacheValueScales] = s.Values;
        }

        var w = new Dictionary<string, WeightInfo>();
        void Add(string name, params long[] dims) => w[name] = W(name, dims);
        Add("token_embedding.weight", Vocab, Hidden);
        Add("output_norm.weight", Hidden);
        for (int i = 0; i < Layers; i++)
        {
            string p = $"layers.{i}.";
            Add(p + "input_norm.weight", Hidden);
            Add(p + "post_attention_norm.weight", Hidden);
            Add(p + "attention.q.weight", Heads * D, Hidden);
            Add(p + "attention.k.weight", Kv * D, Hidden);
            Add(p + "attention.v.weight", Kv * D, Hidden);
            Add(p + "attention.o.weight", Hidden, Heads * D);
            Add(p + "mlp.gate.weight", Ffn, Hidden);
            Add(p + "mlp.up.weight", Ffn, Hidden);
            Add(p + "mlp.down.weight", Hidden, Ffn);
        }

        var source = new ModelSource { Format = "test", Architecture = "decoder", Metadata = md, Weights = w };
        options.OptimizeGraphs = false;
        return TestHost.Loader.Build(new ModelSourceSet { Primary = source }, options, log);
    }

    private static IEnumerable<StateDefinition> KvCaches(ModelDefinition definition)
        => definition.States.Where(s => s.Kind is StateKind.KeyCache or StateKind.ValueCache).ToList() is { Count: > 0 } caches
            ? caches : throw new InvalidOperationException("no KV caches");

    private sealed class Mem(byte[] data) : IWeightSource
    {
        public long ByteLength => data.Length;
        public void Read(long offset, Span<byte> destination) => data.AsSpan((int)offset, destination.Length).CopyTo(destination);
    }

    private static WeightInfo W(string name, params long[] dims)
    {
        var f = new float[dims.Aggregate(1L, (a, b) => a * b)];
        f.AsSpan().Fill(0.01f);
        return new WeightInfo { Name = name, Type = DataType.F32, Shape = new Shape(dims.Select(d => (Dim)d)), Source = new Mem(MemoryMarshal.AsBytes(f.AsSpan()).ToArray()) };
    }
}
