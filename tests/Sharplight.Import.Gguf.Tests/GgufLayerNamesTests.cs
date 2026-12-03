using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// The importance matrix's llama.cpp names of the recurrent and hybrid mixers (<see cref="GgufLayerNames"/>, #401): every canonical layer
/// weight an architecture's mapping produces must go back to a GGUF name that the same mapping reads as that weight, and back again.
/// </summary>
public class GgufLayerNamesTests
{
    /// <summary>GGUF architectures with recurrent or hybrid layers, a plain decoder, and mappings with tables of their own.</summary>
    public static TheoryData<string> Architectures() =>
    [
        "granitehybrid", "falcon-h1", "mamba", "mamba2", "jamba", "lfm2", "lfm2moe", "lfm3", "plamo2", "nemotron_h", "nemotron_h_moe", "metis16",
        "qwen35", "qwen35moe", "qwen3next", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7", "gigachat4", "kimi-linear", "bailingmoe3", "glm5-next",
        "raon1", "kimi-k3", "llama",
        // Non-recurrent mappings whose own per-layer tables name canonical weights differently from the generic decoder (#409).
        "grok", "zaya1", "inkling", "inkling2", "inkling2_loop", "deepseek4", "deepseek41", "hy_v4_flash", "raon1nano", "mistral-large4", "dots3note",
        "xing4_0", "kimi-k31", "gemma4", "gemma3n", "arctic", "afmoe", "beam", "cogvlm", "dbrx", "chameleon", "glm4moe", "hrm_text", "gpt-oss",
        "k2-horizon", "falcon", "laguna", "limite", "minimax-m3", "spark2_5", "ricursive", "step35", "graniteswitch", "muse-spark", "plamo3",
        "bailingmoe2", "dots1", "minimax-m2", "hy_v3", "seed_oss", "talkie", "grovemoe",
    ];

    /// <summary>
    /// A metadata view in which layer 3 is a recurrent layer and layers 0-2 attention layers of every kind the latent decoder knows (delta attention: no key/value heads;
    /// GigaChat4: a recurrent-layer flag).
    /// </summary>
    private static GgufMetadataView RecurrentLayerView(string arch) => new(new Dictionary<string, object>
    {
        ["general.architecture"] = arch,
        [$"{arch}.block_count"] = 4u,
        [$"{arch}.attention.head_count_kv"] = new uint[] { 4, 4, 4, 0 },
        [$"{arch}.attention.recurrent_layers"] = new[] { false, false, false, true },
    }, arch);

    [Theory]
    [MemberData(nameof(Architectures))]
    public void Product_weights_go_back_to_names_the_mapping_reads(string arch)
    {
        var mapping = GgufArchitectureMappings.Find(arch);
        Assert.NotNull(mapping);
        var view = RecurrentLayerView(arch);
        // The canonical names the architecture's GGUF names produce (a more specific table shadows a key of a later one, as PLaMo-2's ssm_x).
        var produced = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (gguf, c) in GgufLayerNames.SpecificTables(arch).SelectMany(t => t))
        {
            produced.TryAdd(gguf, c);
        }

        var canonicals = produced.Values.Where(c => c.EndsWith(".weight", StringComparison.Ordinal)).Distinct().ToList();
        var failures = new List<string>();
        foreach (string suffix in canonicals)
        {
            // Layer 3 is the recurrent one, layer 0 an attention layer (delta-attention hybrids name both kinds' projections attn_*).
            int layer = suffix.StartsWith("linear_attention.", StringComparison.Ordinal) ? 3 : 0;
            string canonical = $"layers.{layer}.{suffix}";
            string gguf = ImportanceMatrixFile.ToGgufName(canonical, arch);
            string? back = mapping.MapWeightName(gguf, view);
            if (back != canonical)
            {
                failures.Add($"{canonical} -> {gguf} -> {back ?? "(none)"}");
            }

            var roundTripMapping = ImportanceMatrixFile.ToCanonical(new Dictionary<string, float[]> { [gguf] = [1f] }, [canonical], arch, null);
            var roundTrip = roundTripMapping.Canonical;
            var unmapped = roundTripMapping.Unmapped;
            Assert.Empty(unmapped);
            Assert.Equal(canonical, Assert.Single(roundTrip.Keys));
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    [Theory]
    [MemberData(nameof(Architectures))]
    public void Each_gguf_name_comes_back_from_its_canonical_name(string arch)
    {
        // ToGgufName(ToCanonical(n)) == n for every llama.cpp name n that is the first of its canonical name in the architecture's tables
        // (aliases such as Falcon-H1's suffix-less "ffn_norm" map to the same canonical name and come back as the first).
        var first = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (gguf, canonical) in GgufLayerNames.SpecificTables(arch).SelectMany(t => t).Concat(DecoderGgufMapping.LayerTensors))
        {
            first.TryAdd(canonical, gguf);
        }

        foreach (var (canonical, gguf) in first)
        {
            string name = $"blk.7.{gguf}";
            var mappedMapping = ImportanceMatrixFile.ToCanonical(new Dictionary<string, float[]> { [name] = [1f] }, [$"layers.7.{canonical}"], arch, null);
            var mapped = mappedMapping.Canonical;
            Assert.Equal(name, ImportanceMatrixFile.ToGgufName(Assert.Single(mapped.Keys), arch));
        }
    }

    [Theory]
    [InlineData("granitehybrid", "layers.0.ssm.in.weight", "blk.0.ssm_in.weight")]
    [InlineData("granitehybrid", "layers.0.ssm.out.weight", "blk.0.ssm_out.weight")]
    [InlineData(null, "layers.0.ssm.in.weight", "blk.0.ssm_in.weight")]
    [InlineData(null, "layers.5.ssm.out.weight", "blk.5.ssm_out.weight")]
    [InlineData("nemotron_h", "layers.1.ssm.in.weight", "blk.1.ssm_in.weight")]
    [InlineData("plamo2", "layers.1.ssm.bcdt.weight", "blk.1.ssm_x.weight")]
    [InlineData("plamo2", "layers.1.ssm.dt.weight", "blk.1.ssm_dt.weight")]
    [InlineData("lfm2", "layers.2.shortconv.in.weight", "blk.2.shortconv.in_proj.weight")]
    [InlineData("lfm2", "layers.2.shortconv.out.weight", "blk.2.shortconv.out_proj.weight")]
    [InlineData("qwen35", "layers.0.linear_attention.qkv.weight", "blk.0.attn_qkv.weight")]
    [InlineData("qwen35", "layers.0.linear_attention.z.weight", "blk.0.attn_gate.weight")]
    [InlineData("qwen35", "layers.0.linear_attention.out.weight", "blk.0.ssm_out.weight")]
    [InlineData(null, "layers.0.linear_attention.out.weight", "blk.0.ssm_out.weight")]
    [InlineData("gigachat4", "layers.0.linear_attention.out.weight", "blk.0.ssm_out.weight")]
    [InlineData("kimi-linear", "layers.0.linear_attention.out.weight", "blk.0.attn_output.weight")]
    [InlineData("kimi-linear", "layers.0.linear_attention.q.weight", "blk.0.attn_q.weight")]
    [InlineData("kimi-linear", "layers.0.linear_attention.decay_down.weight", "blk.0.ssm_f_a.weight")]
    [InlineData("kimi-linear", "layers.0.attention.q.weight", "blk.0.attn_q.weight")]
    [InlineData("rwkv6", "layers.0.time_mix.decay_down.weight", "blk.0.time_mix_decay_w1.weight")]
    [InlineData("rwkv7", "layers.0.time_mix.decay_down.weight", "blk.0.time_mix_w1.weight")]
    [InlineData("rwkv7", "layers.0.time_mix.key.weight", "blk.0.time_mix_key.weight")]
    [InlineData("rwkv7", "layers.0.channel_mix.value.weight", "blk.0.channel_mix_value.weight")]
    [InlineData("granitehybrid", "layers.3.mlp.experts.up.weight", "blk.3.ffn_up_exps.weight")]
    [InlineData("granitehybrid", "lm_head.weight", "output.weight")]
    [InlineData("grok", "layers.0.mlp.shared.gate.weight", "blk.0.ffn_gate.weight")]
    [InlineData("grok", "layers.0.mlp.shared.down.weight", "blk.0.ffn_down.weight")]
    [InlineData("llama", "layers.0.mlp.shared.down.weight", "blk.0.ffn_down_shexp.weight")]
    [InlineData("zaya1", "layers.1.mlp.router.fc1.weight", "blk.1.ffn_router_fc1.weight")]
    [InlineData("zaya1", "layers.1.mlp.router.out.weight", "blk.1.ffn_router_out.weight")]
    [InlineData("inkling", "layers.0.attention.relative.weight", "blk.0.attn_r.weight")]
    [InlineData("inkling2", "layers.0.attention.relative.weight", "blk.0.attn_rel.weight")]
    [InlineData("hy_v4_flash", "layers.0.mlp.latent_up.weight", "blk.0.ffn_routed_up.weight")]
    [InlineData("kimi-k3", "layers.0.mlp.latent_down.weight", "blk.0.ffn_routed_down.weight")]
    [InlineData("llama", "layers.0.mlp.latent_down.weight", "blk.0.ffn_latent_down.weight")]
    [InlineData("deepseek4", "layers.0.attention.o.weight", "blk.0.attn_output_b.weight")]
    [InlineData("qwen35", "layers.0.attention.indexer.k.weight", "blk.0.indexer.k_proj.weight")]
    [InlineData("glm5-next", "layers.0.attention.indexer.k.weight", "blk.0.indexer.attn_k.weight")]
    public void Weights_take_the_architectures_llama_cpp_names(string? arch, string canonical, string gguf)
    {
        Assert.Equal(gguf, ImportanceMatrixFile.ToGgufName(canonical, arch));
    }

    [Fact]
    public void Llama_imatrix_mamba_names_map_without_package_names()
    {
        var values = new Dictionary<string, float[]> { ["blk.0.ssm_in.weight"] = [1f], ["blk.0.ssm_out.weight"] = [2f], ["blk.1.attn_q.weight"] = [3f] };
        var mappedMapping = ImportanceMatrixFile.ToCanonical(values, "granitehybrid");
        var mapped = mappedMapping.Canonical;
        var unmapped = mappedMapping.Unmapped;
        Assert.Empty(unmapped);
        Assert.Equal(["layers.0.ssm.in.weight", "layers.0.ssm.out.weight", "layers.1.attention.q.weight"], mapped.Keys.Order(StringComparer.Ordinal));
        var generic = ImportanceMatrixFile.ToCanonical(values);
        Assert.DoesNotContain(generic.Canonical.Keys, k => k.StartsWith("blk.", StringComparison.Ordinal));
        Assert.Empty(generic.Unmapped);
    }
}
