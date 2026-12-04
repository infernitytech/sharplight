using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// MoonViT towers and projectors of Hugging Face Kimi checkpoints → the canonical vision vocabulary documented on
/// <c>Sharplight.Vision.VisionParameters</c>, with the same keys as the GGUF <c>kimivl</c> / <c>kimik25</c> / <c>kimik31</c> mmprojs:
/// <list type="bullet">
/// <item>Kimi-VL (<c>kimi_vl</c>, remote code): <c>vision_tower.patch_embed.{proj,pos_emb}</c>, <c>vision_tower.encoder.blocks.N.{norm0,norm1,wqkv,wo,
/// mlp.fc0,mlp.fc1}</c>, <c>vision_tower.encoder.final_layernorm</c>, <c>multi_modal_projector.{pre_norm,linear_1,linear_2}</c>;</item>
/// <item>Kimi K2.5 / K2.6 (<c>kimi_k25</c>): the same tower with <c>mm_projector.{pre_norm,proj.0,proj.2}</c>, or the names transformers' native
/// <c>kimi_k25</c> saves (<c>model.vision_tower.layers.N.{norm1,norm2,attn.{q,k,v}_proj,attn.proj,mlp.fc1,mlp.fc2}</c>,
/// <c>model.vision_tower.patch_embed.pos_emb.position_embeddings</c>, <c>model.mm_projector.{pre_norm,in_proj,out_proj}</c>);</item>
/// <item>Kimi K3.1 (<c>kimi_k31</c>, <c>mm_projector_type</c> <c>patchmergerv2</c>): RMS norms (<c>norm_type</c> <c>rmsnorm</c>), no biases, attention
/// <c>qkv_hidden_size</c> wide, a bilinear position grid (<c>pos_emb_interpolation_mode</c>) and <c>mm_projector.{proj.0,proj.2,post_norm}</c>.</item>
/// </list>
/// The published checkpoints keep MoonViT's complex-rope row order in <c>wqkv</c> (rotation pairs (2i, 2i + 1), pair 2j by the column and 2j + 1
/// by the row): canonical <c>rope.layout</c> <c>alternating</c>, no permutation. transformers' native names carry q / k rows permuted by its
/// <c>PermuteForRope</c> (per head [D/2, 2] → [2, D/2], rotate-half); they are permuted back to the complex order here, so every layout is
/// <c>alternating</c>. (llama.cpp's converter permutes K2.5 / K3.1 pairs into <c>pairwise</c> instead.) The learned position grid [H, W, C] is
/// read in raster order as f32. Preprocessing: MoonViT's navit resize (<c>resize.mode</c> <c>navit</c>, PIL bicubic, black padding) within
/// <c>in_token_limit</c> (Kimi-VL's <c>preprocessor_config.json</c>) or <c>media_proc_cfg.in_patch_limit</c> (K2.5 / K3.1) patches and
/// <c>patch_limit_on_one_side</c> patches per side.
/// </summary>
internal static partial class KimiVisionHfMapping
{
    private const string ImageToken = "<|media_pad|>";

    [GeneratedRegex(@"^(?:encoder\.blocks|layers)\.(\d+)\.(.+)$")]
    private static partial Regex Block();

    /// <summary>Per-block tensors of the published layout and of transformers' native one, suffix → canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_block = new(StringComparer.Ordinal)
    {
        ["norm0"] = "input_norm",
        ["norm1"] = "post_attention_norm",
        ["wqkv"] = "attention.qkv",
        ["wo"] = "attention.o",
        ["mlp.fc0"] = "mlp.up",
        ["mlp.fc1"] = "mlp.down",
    };

    private static readonly Dictionary<string, string> s_nativeBlock = new(StringComparer.Ordinal)
    {
        ["norm1"] = "input_norm",
        ["norm2"] = "post_attention_norm",
        ["attn.q_proj"] = "attention.q",
        ["attn.k_proj"] = "attention.k",
        ["attn.v_proj"] = "attention.v",
        ["attn.proj"] = "attention.o",
        ["mlp.fc1"] = "mlp.up",
        ["mlp.fc2"] = "mlp.down",
    };

    /// <summary>Projector modules (below the projector prefix), module → canonical module.</summary>
    private static readonly Dictionary<string, string> s_projector = new(StringComparer.Ordinal)
    {
        ["pre_norm"] = "vision.merger.norm",
        ["linear_1"] = "vision.merger.up",
        ["linear_2"] = "vision.merger.down",
        ["proj.0"] = "vision.merger.up",
        ["proj.2"] = "vision.merger.down",
        ["in_proj"] = "vision.merger.up",
        ["out_proj"] = "vision.merger.down",
        ["post_norm"] = "vision.merger.out_norm",
    };

    private static readonly string[] s_towerPrefixes = ["vision_tower.", "model.vision_tower."];

    private static readonly string[] s_projectorPrefixes = ["multi_modal_projector.", "mm_projector.", "model.mm_projector."];

    /// <summary>Whether <paramref name="name"/> belongs to the tower or its projector.</summary>
    public static bool IsVisionTensor(string name)
        => s_towerPrefixes.Any(p => name.StartsWith(p, StringComparison.Ordinal)) || s_projectorPrefixes.Any(p => name.StartsWith(p, StringComparison.Ordinal));

    /// <summary>The checkpoint's <c>vision_config</c>, when it has a MoonViT tower this mapping reads (projector <c>patchmerger</c> / <c>patchmergerv2</c>).</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static JsonElement? VisionConfig(HfConfig c)
        => c.Root.TryGetProperty("vision_config", out var vc) && vc.ValueKind == JsonValueKind.Object
           && (!vc.TryGetProperty("mm_projector_type", out var t) || t.GetString() is "patchmerger" or "patchmergerv2")
            ? vc
            : null;

    /// <summary>Attention heads of the tower.</summary>
    /// <param name="vc">The <c>vision_config</c>.</param>
    public static int Heads(JsonElement vc) => Int(vc, "num_attention_heads", "vt_num_attention_heads");

    /// <summary>Adds <c>{architecture}.vision.*</c> when the checkpoint has a MoonViT <c>vision_config</c>.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <param name="textHiddenSize">Width of the language model's embeddings.</param>
    /// <param name="defaultPatchLimit">The processor's default patch limit (Kimi-VL 4096, K2.5 16384, K3.1 65536).</param>
    public static void AddVisionHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture, int textHiddenSize, int defaultPatchLimit)
    {
        if (VisionConfig(c) is not { } vc)
        {
            return;
        }

        string a = architecture + ".vision.";
        int hidden = Int(vc, "hidden_size", "vt_hidden_size");
        int heads = Heads(vc);
        int patch = IntOr(vc, 14, "patch_size");
        bool rms = vc.TryGetProperty("norm_type", out var nt) && nt.GetString() is "rmsnorm" or "rms_norm" or "rms";
        md[a + "layer_count"] = Int(vc, "num_hidden_layers", "vt_num_hidden_layers");
        md[a + "hidden_size"] = hidden;
        md[a + "ffn_hidden_size"] = Int(vc, "intermediate_size", "vt_intermediate_size");
        md[a + "head_count"] = heads;
        if (vc.TryGetProperty("qkv_hidden_size", out var qkv) && qkv.ValueKind == JsonValueKind.Number && qkv.GetInt32() != hidden)
        {
            md[a + "head_dim"] = qkv.GetInt32() / heads;   // K3.1's wider attention
        }

        // MoonViT's nn.LayerNorm keeps its default 1e-5; K3.1's RMS norms use torch's default (the float32 machine epsilon), as llama.cpp reads them.
        md[a + "norm_eps"] = Number(vc, "norm_eps", "layer_norm_eps", "rms_norm_eps") is { } eps ? (float)eps : rms ? 1.1920929e-07f : 1e-5f;
        md[a + "norm.type"] = rms ? "rms" : "layer";
        md[a + "activation"] = Activation(vc.TryGetProperty("activation_func", out var af) ? af.GetString()
            : vc.TryGetProperty("hidden_act", out var ha) ? ha.GetString() : null, "gelu_tanh");
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = 3;
        md[a + "spatial_merge_size"] = vc.TryGetProperty("merge_kernel_size", out var mk) && mk.ValueKind == JsonValueKind.Array ? mk[0].GetInt32()
            : mk.ValueKind == JsonValueKind.Number ? mk.GetInt32() : 2;
        md[a + "position_embedding_count"] = IntOr(vc, 64, "init_pos_emb_height", "pos_emb_height") * IntOr(vc, 64, "init_pos_emb_width", "pos_emb_width");
        md[a + "position_embedding.interpolation"] = vc.TryGetProperty("pos_emb_interpolation_mode", out var im) && im.GetString() == "bilinear"
            ? "bilinear_half_pixel"   // F.interpolate(mode="bilinear", align_corners=False)
            : "bicubic";
        md[a + "rope.base"] = vc.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object && Number(rp, "rope_theta") is { } theta
            ? (float)theta : 10000f;
        md[a + "rope.layout"] = "alternating";
        md[a + "out_hidden_size"] = vc.TryGetProperty("text_hidden_size", out var th) && th.ValueKind == JsonValueKind.Number ? th.GetInt32() : textHiddenSize;
        md[a + "merger.activation"] = Activation(vc.TryGetProperty("projector_hidden_act", out var pa) ? pa.GetString() : null, "gelu");
        md[a + "merger.norm_eps"] = Number(vc, "projector_ln_eps") is { } peps ? (float)peps : 1e-5f;

        // The image processor's settings: Kimi-VL's preprocessor_config.json holds them at the root, K2.5 / K3.1 below media_proc_cfg.
        using var pre = ReadPreprocessorConfig(c.Directory);
        JsonElement? proc = pre is null ? null
            : pre.RootElement.TryGetProperty("media_proc_cfg", out var mpc) && mpc.ValueKind == JsonValueKind.Object ? mpc : pre.RootElement;
        long limit = proc is { } p && Number(p, "in_patch_limit", "in_token_limit") is { } l ? (long)l : defaultPatchLimit;
        md[a + "min_pixels"] = 0L;
        md[a + "max_pixels"] = limit * patch * patch;
        if (proc is { } p2 && Number(p2, "patch_limit_on_one_side") is { } side)
        {
            md[a + "resize.side_limit"] = (int)side;
        }

        md[a + "image_mean"] = Floats(proc, "image_mean") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_std"] = Floats(proc, "image_std") ?? [0.5f, 0.5f, 0.5f];
        md[a + "resize.mode"] = "navit";
        md[a + "resize.pass_order"] = "pillow";
        md[a + "image_token"] = ImageToken;
        if (vc.TryGetProperty("mm_projector_type", out var mpt) && mpt.GetString() == "patchmergerv2")
        {
            // K3.1's prompt (#167, as the kimik31 mmproj): the template's plain-text placeholder, then <|media_begin|>image WxH<|media_content|>.
            md[a + "image_placeholder"] = "<|kimi_image_placeholder|>";
            md[a + "image_prompt"] = "kimi_k31";
        }
    }

    /// <summary>
    /// Maps one tower or projector tensor; null when it has no canonical counterpart. Tensors the tower never reads (the video frames'
    /// time embedding) map to an empty list.
    /// </summary>
    /// <param name="rawName">The checkpoint's tensor name.</param>
    /// <param name="t">The tensor.</param>
    /// <param name="heads">Attention heads of the tower (for the native q / k rows).</param>
    public static IReadOnlyList<WeightInfo>? MapVisionTensor(string rawName, SafetensorsTensor t, int heads)
    {
        var w = t.ToWeightInfo();
        if (s_projectorPrefixes.FirstOrDefault(p => rawName.StartsWith(p, StringComparison.Ordinal)) is { } projectorPrefix)
        {
            string rest = rawName[projectorPrefix.Length..];
            int dot = rest.LastIndexOf('.');
            return dot > 0 && s_projector.TryGetValue(rest[..dot], out var module) ? [Plain(w, $"{module}.{rest[(dot + 1)..]}")] : null;
        }

        string? towerPrefix = s_towerPrefixes.OrderByDescending(p => p.Length).FirstOrDefault(p => rawName.StartsWith(p, StringComparison.Ordinal));
        if (towerPrefix is null)
        {
            return null;
        }

        string name = rawName[towerPrefix.Length..];
        bool native = towerPrefix == "model.vision_tower.";
        switch (name)
        {
            case "patch_embed.proj.weight":
                // The convolution [hidden, C, p, p] is the canonical kernel [hidden, C·p·p] (channel, row, column).
                return [w.As("vision.patch_embed.weight", new Shape(w.Shape[0].Fixed, w.Shape.Elements() / w.Shape[0].Fixed))];
            case "patch_embed.proj.bias":
                return [Plain(w, "vision.patch_embed.bias")];
            case "patch_embed.pos_emb.weight" or "patch_embed.pos_emb.position_embeddings":
                // [H, W, C] in raster order; the bicubic / bilinear resample reads the table as an f32 activation.
                long channels = w.Shape[w.Shape.Rank - 1].Fixed;
                return [WeightValues.ToF32(w, "vision.position_embedding.weight", new Shape(w.Shape.Elements() / channels, channels))];
            case "patch_embed.pos_emb.time_weight" or "patch_embed.pos_emb.time_position_embeddings":
                return [];   // video frames only: a still image has no temporal term
            case "encoder.final_layernorm.weight" or "final_layernorm.weight":
                return [Plain(w, "vision.post_norm.weight")];
            case "encoder.final_layernorm.bias" or "final_layernorm.bias":
                return [Plain(w, "vision.post_norm.bias")];
        }

        var m = Block().Match(name);
        if (!m.Success)
        {
            return null;
        }

        string suffix = m.Groups[2].Value;
        int dotIndex = suffix.LastIndexOf('.');
        if (dotIndex <= 0)
        {
            return null;
        }

        string module2 = suffix[..dotIndex];
        string kind = suffix[(dotIndex + 1)..];
        // The published blocks are encoder.blocks.N; transformers' native ones are layers.N below model.vision_tower.
        bool nativeBlock = native && name.StartsWith("layers.", StringComparison.Ordinal);
        if (!(nativeBlock ? s_nativeBlock : s_block).TryGetValue(module2, out var canonical))
        {
            return null;
        }

        string target = $"vision.layers.{m.Groups[1].Value}.{canonical}.{kind}";
        if (nativeBlock && module2 is "attn.q_proj" or "attn.k_proj")
        {
            return [Plain(ComplexRopeOrder(w, target, heads), target)];
        }

        return [Plain(w, target)];
    }

    /// <summary>
    /// Inverse of transformers' <c>PermuteForRope</c>: per head the rows [2, D/2] (rotate-half halves) back to [D/2, 2] (MoonViT's complex pairs).
    /// </summary>
    private static WeightInfo ComplexRopeOrder(WeightInfo w, string name, int heads)
    {
        long rows = w.Shape[0].Fixed;
        long half = rows / heads / 2;
        var order = new List<(long, long)>((int)rows);
        for (long h = 0; h < heads; h++)
        {
            for (long j = 0; j < half; j++)
            {
                for (long t = 0; t < 2; t++)
                {
                    order.Add((h * 2 * half + t * half + j, 1));
                }
            }
        }

        return w.GatherRows(name, order);
    }

    private static int Int(JsonElement vc, params string[] keys)
        => keys.Select(k => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : (int?)null).FirstOrDefault(v => v is not null)
           ?? throw new InvalidDataException($"config.json vision_config.{keys[0]} is missing.");

    private static int IntOr(JsonElement vc, int fallback, params string[] keys)
        => keys.Select(k => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : (int?)null).FirstOrDefault(v => v is not null) ?? fallback;

    private static double? Number(JsonElement e, params string[] keys)
        => keys.Select(k => e.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : (double?)null).FirstOrDefault(v => v is not null);

    private static float[]? Floats(JsonElement? e, string key)
        => e is { } o && o.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;

    private static string Activation(string? act, string fallback) => act switch
    {
        null => fallback,
        "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" or "gelu_tanh" => "gelu_tanh",
        "gelu" => "gelu",
        "silu" or "swish" => "silu",
        _ => throw new NotSupportedException($"Kimi vision: activation '{act}' is not supported."),
    };

    private static JsonDocument? ReadPreprocessorConfig(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true }) : null;
    }

    /// <summary>Norm weights and biases (vectors) are held as f32; matrices stay in their stored type.</summary>
    private static WeightInfo Plain(WeightInfo w, string name) => w.Shape.Rank == 1 ? WeightValues.ToF32(w, name) : WeightTransforms.Plain(w, name);
}
