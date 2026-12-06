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
/// #1956), else <c>f8e4m3_b32</c>; a requested type wins.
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

    private static ModelDefinition Build(string? declared, AdapterOptions options, Action<string>? log, bool? unitScales = null)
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
