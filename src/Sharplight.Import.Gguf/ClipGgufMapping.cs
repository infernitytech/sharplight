using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp vision projector files ("mmproj", GGUF architecture <c>clip</c>) → the canonical vision vocabulary documented on
/// <c>Sharplight.Vision.VisionParameters</c>. The file's <c>clip.projector_type</c> selects the tower layout and the text
/// architecture it belongs to; supported: <c>qwen3vl_merger</c> (Qwen3-VL / Qwen3.5 family ViT with 2×2 patch merger), <c>qwen2vl_merger</c>
/// (Qwen2-VL: no learned positions, quick-GELU MLP) and <c>qwen2.5vl_merger</c> (Qwen2.5-VL: RMS norms, gated SiLU MLP, windowed attention with a
/// full-attention layer every <c>clip.vision.n_wa_pattern</c> layers). A <c>qwen3vl_merger</c> tower with DeepStack layers
/// (<c>clip.vision.is_deepstack_layers</c>, Qwen3-VL) belongs to the canonical <c>decoder</c> (the Qwen3-VL language model), one without to
/// <c>qwen3_5</c>; Qwen2-VL and Qwen2.5-VL towers belong to <c>decoder</c>. Older files store separate q/k/v projections and some swap the
/// names of the MLP's up and down projections (recognised by their shapes, as llama.cpp does). <c>paddleocr</c> (PaddleOCR-VL's SigLIP tower:
/// learned position grid sized by its tensor, 2-D rotary embedding, trunk post-norm <c>v.post_ln</c>, projector <c>mm.input_norm</c> /
/// <c>mm.1</c> / <c>mm.2</c>) and <c>glm4v</c> (GLM-4.1V: patch norm, bicubic position grid, convolution merger, GLM projector; GLM-OCR's files have neither table nor patch norm, but q/k norms) belong to
/// <c>decoder</c>; <c>hunyuanvl</c> (HunyuanOCR / Hunyuan-VL: half-pixel bilinear position grid, perceiver projector with convolution
/// merger, newline column, begin / end rows and RMS norms) and <c>cogvlm</c> (CogVLM's EVA2-CLIP: fixed image size, class token, post-norm blocks,
/// GLU projector, begin / end rows; the language model's visual experts are in the text file) to <c>decoder</c> as well,
/// as do <c>deepseekocr</c> (DeepSeek-OCR and Unlimited-OCR: SAM and CLIP stages) and <c>deepseekocr2</c> (DeepSeek-OCR-2: SAM and a
/// query encoder), see ClipGgufMapping.DeepseekOcr.cs. <c>gemma3</c> (Gemma 3's SigLIP tower: fixed square image, 4×4 average pooling, soft-embedding
/// norm and input projection, image rows framed by <c>&lt;start_of_image&gt;</c> / <c>&lt;end_of_image&gt;</c>) and <c>gemma4uv</c> (Gemma 4 unified, Google's QAT GGUF mmproj: encoder-free
/// 48-pixel patch embedding between LayerNorms, axial position tables, weightless RMS norm and input projection; the <c>gemma4ua</c> audio half is not read) and <c>idefics3</c> (SmolVLM: SigLIP
/// tower on tiles plus an overview, pixel shuffle and a linear projection, the Idefics3 prompt layout) belong to <c>decoder</c> too. <c>lfm2</c>
/// (LFM2-VL: SigLIP 2 NaFlex tower on smart-resized views or tiles plus a thumbnail, antialiased resampling of the position grid, pixel unshuffle,
/// LayerNorm and GELU MLP, the LFM2-VL prompt layout) belongs to <c>hybrid</c> (the LFM2 language model), as does <c>lfm3vl</c> (LFM3-VL: RMS-norm
/// trunk of gated depthwise-convolution and grouped-query attention layers with per-head query / key norms and axial 2-D rotary embedding, patch
/// embedding norm, no position table, the Qwen2-VL merger (LayerNorm per patch, 2×2 merge, exact-GELU MLP), smart resize; the LFM3 language model). <c>pixtral</c> (Pixtral, Mistral Small 3.x,
/// Ministral 3: RMS-norm ViT with interleaved 2-D rotary embedding, optional patch merger, GELU projector and an <c>[IMG_BREAK]</c> row after every
/// image row but the last) belongs to <c>decoder</c> (the <c>mistral3</c> / <c>llama</c> text models). <c>internvl</c> (InternVL 2.5 / 3 / 3.5: InternViT with a
/// class row per tile, layer scales, LayerNorm or (6B ViT) RMS norms with full-width query / key norms, pixel shuffle and the LayerNorm-GELU
/// projector on the model's dynamic tiling, rows framed by <c>&lt;img&gt;</c> / <c>&lt;/img&gt;</c>) belongs to <c>decoder</c> (Qwen2 / Qwen3 / InternLM2 text models).
/// <c>minicpmv4_6</c> (MiniCPM-V 4.6: SigLIP tower with NaViT position buckets, the window-attention ViT merger after layer
/// <c>clip.vision.wa_layer_indexes</c>[0] unless the file is a "4x" one (<c>clip.vision.projector.scale_factor</c> 2), trunk post-norm and the 2×2
/// DownsampleMLP, on llava-uhd slices with the &lt;image&gt; / &lt;slice&gt; prompt) belongs to <c>qwen3_5</c>, as does <c>minicpmv4_7</c> (MiniCPM-V 4.7: the
/// same tower, the overview and the slices on one canvas of M-RoPE positions). <c>inkling2v</c> (Inkling 2 Mini / Small:
/// ViT with a class row, layer scales, a pre-norm of the trunk input and pairwise 2-D rotary embedding, the 2×2 merger MLP, padded unresized images)
/// belongs to <c>block_residual_decoder</c>. <c>kimivl</c> (Kimi-VL), <c>kimik25</c> (Kimi K2.5) and <c>kimik31</c> (Kimi K3.1): MoonViT with a learned position
/// grid and 2-D rotary embedding, the 2×2 merger MLP, navit resize with black padding; they belong to <c>latent_decoder</c> (deepseek2 / kimi-k31).
/// <c>llama4</c> (Llama 4 Scout / Maverick: unfold patch
/// embedding, a class row per tile appended after its patches, pre / post LayerNorms, pairwise 2-D rope, pixel shuffle and the two-layer GELU
/// adapter before the projector, on Llama4ImageProcessor's tiles with the Llama4Processor prompt) belongs to <c>decoder</c> (the Llama 4 MoE text model).
/// <c>hy_v4_flash</c> (Hy4-flash: HunyuanVL's trunk and convolution merger with a newline column, no output projection, M-RoPE image rows) belongs to
/// <c>latent_decoder</c> (the <c>hy_v4_flash</c> text model).
/// <c>resampler</c> (the older MiniCPM-V releases: the same SigLIP tower and slicing, then the perceiver resampler; the prompt by
/// <c>clip.minicpmv_version</c>) belongs to <c>decoder</c> (Llama 3, Qwen2, MiniCPM 4 and Qwen3 text models).
/// The source is imported with the canonical id of the text architecture so adapters can use it as an auxiliary
/// source with role <c>mmproj</c>.
/// </summary>
internal sealed partial class ClipGgufMapping : IGgufArchitectureMapping, IGgufWeightTransformer
{
    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["clip"];

    /// <summary>Placeholder; the real id depends on the projector type (see <see cref="ResolveArchitecture"/>).</summary>
    public string Architecture => "clip";

    /// <inheritdoc/>
    public bool IsProjector => true;

    /// <inheritdoc/>
    /// <remarks>
    /// llama.cpp's speech gen projectors share the architecture name: Pocket TTS' goes to <see cref="PocketTtsGenGgufMapping"/>, Qwen3-TTS' to
    /// <see cref="Qwen3TtsGenGgufMapping"/>.
    /// </remarks>
    public IGgufArchitectureMapping ForLayout(GgufMetadataView gguf)
        => PocketTtsGenGgufMapping.Matches(gguf) ? PocketTtsGenGgufMapping.Instance : Qwen3TtsGenGgufMapping.Matches(gguf) ? Qwen3TtsGenGgufMapping.Instance : this;

    /// <summary>
    /// Tower layout of one <c>clip.projector_type</c>: the text architecture it belongs to, the processor defaults the file omits, GGUF names whose
    /// canonical name differs from the Qwen towers' (<c>Names</c>, checked first) and canonical hyper-parameters the file does not store
    /// (<c>Extra</c>, without the <c>{architecture}.vision.</c> prefix). <c>ClassToken</c>: an EVA2-CLIP tower whose first position row belongs to
    /// the class token (<c>v.class_embd</c>) and whose images are resized to the fixed square <c>clip.vision.image_size</c>. <c>ExactGelu</c>:
    /// <c>clip.use_gelu</c> means the exact GELU of the checkpoint (llama.cpp runs every GELU as the tanh approximation). <c>DefaultMerge</c>: the
    /// merge size when the file has neither <c>clip.vision.spatial_merge_size</c> nor <c>clip.vision.projector.scale_factor</c>. <c>FixedSize</c>:
    /// images are resized to the square <c>clip.vision.image_size</c>. <c>Tiled</c>: images are cut into tiles of that size (Idefics3).
    /// <c>Lfm2Tiles</c>: LFM2-VL's views (<c>clip.vision.preproc_*</c> tiling keys with llama.cpp's defaults for older files, 64..256 image tokens).
    /// <c>MinTokens</c> / <c>MaxTokens</c> (when <c>MaxTokens</c> &gt; 0): the smart resize's bounds in merged tokens (llama.cpp's
    /// <c>set_limit_image_tokens</c>), used when the file stores no pixel bounds. <c>ProjectorWidth</c>: the embedding width is the row count of
    /// <c>mm.2.weight</c> (Pixtral files store an unrelated <c>clip.vision.projection_dim</c>). <c>InternVlTiles</c>: InternVL's dynamic tiling into tiles
    /// of <c>clip.vision.image_size</c> (<c>clip.vision.preproc_min_tiles</c> / <c>_max_tiles</c>, llama.cpp's defaults 1 and 12), a class row per view
    /// (row 0 of the position table is the class token's), RMS norms when the blocks' norms have no bias (the 6B ViT) and full-width query / key norms
    /// when the file has them. <c>MiniCpmVSlices</c>: MiniCPM-V's llava-uhd slices of <c>clip.vision.image_size</c> (the processor's scale_resolution),
    /// at most <c>clip.vision.max_slice_nums</c> (default 9), and the ViT merger after layer <c>clip.vision.wa_layer_indexes</c>[0] when the merge size is 4.
    /// <c>Resampler</c>: the perceiver resampler of the older MiniCPM-V releases (<c>resampler.*</c>; queries from <c>resampler.query</c>, width from
    /// <c>resampler.proj.weight</c>, the prompt by <c>clip.minicpmv_version</c>: 2 = MiniCPM-Llama3-V 2.5, later ones with image ids).
    /// <c>Llama4Tiles</c>: Llama 4's tiles of <c>clip.vision.image_size</c> (at most 16, the processor's max_patches), a class row per view whose position
    /// row is the table's last. <c>PatchScale</c>: the tower's patch side is <c>clip.vision.patch_size</c> times this (Gemma 4 unified folds the
    /// 3×3 pooling into its patch embedding; llama.cpp multiplies the same way).
    /// </summary>
    private sealed record Projector(string Architecture, int TemporalPatchSize, long MinPixels, long MaxPixels, float RopeBase, string DefaultActivation = "gelu_tanh",
        string NormType = "layer", bool LearnedPositions = true, IReadOnlyDictionary<string, string>? Names = null, IReadOnlyDictionary<string, object>? Extra = null,
        bool ClassToken = false, bool ExactGelu = false, bool AxialPositions = false, int DefaultMerge = 2, bool FixedSize = false, bool Tiled = false,
        bool Lfm2Tiles = false, int MinTokens = 0, int MaxTokens = 0, bool ProjectorWidth = false, bool InternVlTiles = false, bool MiniCpmVSlices = false,
        bool Llama4Tiles = false, bool Resampler = false, int PatchScale = 1);

    // Processor defaults of the Qwen3-VL family (the file does not store them; same as its Hugging Face preprocessor_config.json).
    private static readonly Dictionary<string, Projector> s_projectors = new(StringComparer.Ordinal)
    {
        ["qwen3vl_merger"] = new("qwen3_5", TemporalPatchSize: 2, MinPixels: 65536, MaxPixels: 16777216, RopeBase: 10000f),
        // llama.cpp's default MLP activation (neither clip.use_gelu nor clip.use_silu) is the quick GELU of Qwen2-VL.
        // Video (#1068): the text model's <|video_pad|>; Qwen2-VL's time position is the slice index, Qwen2.5-VL's tokens_per_second is not in the
        // file and is 2 in every release. Frame bounds: the video processor's defaults (VisionParameters.DefaultVideoMinPixels / MaxPixels).
        ["qwen2vl_merger"] = new("decoder", TemporalPatchSize: 2, MinPixels: 3136, MaxPixels: 12845056, RopeBase: 10000f, DefaultActivation: "quick_gelu", LearnedPositions: false,
            Extra: new Dictionary<string, object> { ["video.token"] = "<|video_pad|>", ["video.positions_per_second"] = 0f }),
        ["qwen2.5vl_merger"] = new("decoder", TemporalPatchSize: 2, MinPixels: 3136, MaxPixels: 12845056, RopeBase: 10000f, DefaultActivation: "quick_gelu", NormType: "rms", LearnedPositions: false,
            Extra: new Dictionary<string, object> { ["video.token"] = "<|video_pad|>", ["video.positions_per_second"] = 2f }),
        // PaddleOCR-VL: v.post_ln is the trunk's final norm, the projector is mm.input_norm / mm.1 / mm.2 (LayerNorm epsilon 1e-5 in the reference).
        ["paddleocr"] = new("decoder", TemporalPatchSize: 1, MinPixels: 147456, MaxPixels: 2359296, RopeBase: 10000f,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["v.post_ln.bias"] = "vision.post_norm.bias",
                ["mm.input_norm.weight"] = "vision.merger.norm.weight",
                ["mm.input_norm.bias"] = "vision.merger.norm.bias",
                ["mm.1.weight"] = "vision.merger.up.weight",
                ["mm.1.bias"] = "vision.merger.up.bias",
                ["mm.2.weight"] = "vision.merger.down.weight",
                ["mm.2.bias"] = "vision.merger.down.bias",
            },
            Extra: new Dictionary<string, object> { ["merger.norm_eps"] = 1e-5f, ["image_token"] = "<|IMAGE_PLACEHOLDER|>" }),
        // GLM-4.1V: RMS norm after the patch embedding (v.norm_embd), bicubic position grid, final norm v.post_ln, the 2×2 convolution
        // mm.patch_merger and the projector mm.model.fc → mm.post_norm (LayerNorm) → GELU → gated mm.gate / mm.up / mm.down.
        ["glm4v"] = new("decoder", TemporalPatchSize: 2, MinPixels: 12544, MaxPixels: 9633792, RopeBase: 10000f, DefaultActivation: "silu", NormType: "rms",
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.norm_embd.weight"] = "vision.patch_norm.weight",
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["mm.patch_merger.weight"] = "vision.merger.downsample.weight",
                ["mm.patch_merger.bias"] = "vision.merger.downsample.bias",
                ["mm.model.fc.weight"] = "vision.merger.proj.weight",
                ["mm.model.fc.bias"] = "vision.merger.proj.bias",
                ["mm.post_norm.weight"] = "vision.merger.proj_norm.weight",
                ["mm.post_norm.bias"] = "vision.merger.proj_norm.bias",
                ["mm.gate.weight"] = "vision.merger.gate.weight",
                ["mm.up.weight"] = "vision.merger.up.weight",
                ["mm.down.weight"] = "vision.merger.down.weight",
            },
            Extra: new Dictionary<string, object>
            {
                ["merger.norm_eps"] = 1e-5f, ["image_token"] = "<|image|>", ["position_embedding.interpolation"] = "bicubic",
            }),
        // HunyuanOCR / Hunyuan-VL: the 128×128 learned position grid (class-token row already dropped by the converter) resampled half-pixel
        // bilinearly, no rotary embedding; the perceiver projector mm.pre_norm (RMS) → 2×2 convolution mm.0 → GELU → 1×1 convolution mm.2 →
        // newline column v.image_newline → mm.model.fc → begin / end rows mm.image_begin / mm.image_end → mm.post_norm (RMS), the RMS norms
        // with the trunk's epsilon. v.view_seperator is unused.
        ["hunyuanvl"] = new("decoder", TemporalPatchSize: 1, MinPixels: 262144, MaxPixels: 4194304, RopeBase: 0f, ExactGelu: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["mm.pre_norm.weight"] = "vision.merger.norm.weight",
                ["mm.model.fc.weight"] = "vision.merger.out.weight",
                ["mm.model.fc.bias"] = "vision.merger.out.bias",
                ["v.image_newline"] = "vision.merger.row_separator",
                ["mm.image_begin"] = "vision.merger.begin",
                ["mm.image_end"] = "vision.merger.end",
                ["mm.post_norm.weight"] = "vision.merger.out_norm.weight",
                ["v.view_seperator"] = UnusedWeight,
            },
            Extra: new Dictionary<string, object>
            {
                ["image_token"] = "<\uFF5Chy_place\u2581holder\u2581no\u2581102\uFF5C>", ["position_embedding.interpolation"] = "bilinear_half_pixel",
                ["merger.norm.type"] = "rms", ["merger.row_separator"] = true, ["merger.boundary"] = true, ["image_positions"] = "sequential",
            }),
        // Hunyuan v4 Flash (Hy4-flash's vision tower, rmsnorm_mlp_adapter): HunyuanVL's SigLIP-shaped trunk (LayerNorm with the text model's
        // rms_norm_eps, tanh GELU: llama.cpp's FFN_GELU, the reference's bias_activation_fusion; kept by #584, the tower was trained with tanh,
        // see docs/model-support.md "Real tower (#481)") on the learned position grid of
        // max_image_size / patch_size (class row dropped by the converter), resampled as llama.cpp does, half-pixel with the scale factor
        // (n + 0.1) / grid; the projector mm.pre_norm (RMS) → 2×2 convolution mm.0 → exact GELU → 1×1 convolution mm.2 → newline column
        // v.image_newline after every row, no output projection or boundary rows. The chat template frames the placeholder with
        // <｜hy_image▁start:opensource｜> / <｜hy_image▁end:opensource｜>; the language model places the rows on M-RoPE positions (the newline is
        // column nx of the grid).
        ["hy_v4_flash"] = new("latent_decoder", TemporalPatchSize: 1, MinPixels: 4096, MaxPixels: 4194304, RopeBase: 0f,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["mm.pre_norm.weight"] = "vision.merger.norm.weight",
                ["v.image_newline"] = "vision.merger.row_separator",
            },
            Extra: new Dictionary<string, object>
            {
                ["image_token"] = "<\uFF5Chy_image\u2581pad:opensource\uFF5C>", ["position_embedding.interpolation"] = "bilinear_half_pixel",
                ["position_embedding.scale_offset"] = 0.1f, ["merger.norm.type"] = "rms", ["merger.row_separator"] = true,
                ["image_positions"] = "mrope",
            }),
        // CogVLM (EVA2-CLIP): class token, fixed position embedding (row 0 is the class token's), post-norm blocks with exact GELU, the GLU projector
        // mm.model.fc → mm.post_fc_norm (LayerNorm, eps 1e-5) → GELU → SiLU-gated mm.gate / mm.up / mm.down, begin / end rows v.boi / v.eoi. The
        // language model gives the image rows three positions and its visual experts take every image row but the last (as the reference).
        ["cogvlm"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, DefaultActivation: "gelu", ClassToken: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.class_embd"] = "vision.class_embedding",
                ["mm.model.fc.weight"] = "vision.merger.proj.weight",
                ["mm.model.fc.bias"] = "vision.merger.proj.bias",
                ["mm.post_fc_norm.weight"] = "vision.merger.proj_norm.weight",
                ["mm.post_fc_norm.bias"] = "vision.merger.proj_norm.bias",
                ["mm.gate.weight"] = "vision.merger.gate.weight",
                ["mm.up.weight"] = "vision.merger.up.weight",
                ["mm.down.weight"] = "vision.merger.down.weight",
                ["v.boi"] = "vision.merger.begin",
                ["v.eoi"] = "vision.merger.end",
            },
            Extra: new Dictionary<string, object>
            {
                ["norm.placement"] = "post", ["class_token"] = true, ["spatial_merge_size"] = 1, ["merger.activation"] = "silu", ["merger.norm_eps"] = 1e-5f,
                ["merger.boundary"] = true, ["image_positions"] = "grouped", ["media_weight_rows"] = "all_but_last", ["image_token"] = "<unk>",
            }),
        // Gemma 4 (gemma4v): RMS sandwich blocks with per-head q/k norms and weightless v norm, unscaled attention, two position tables (x, y; the
        // file's [2, rows, hidden]), a split-halves 2-D rope (base 100), 3×3 average pooling scaled by √hidden, standardization (v.std_bias /
        // v.std_scale; E2B / E4B have none), then a weightless RMS norm and mm.input_projection. E2B / E4B's linears carry clamp bounds
        // (v.blk.N.<linear>.{input,output}_{min,max}, Gemma 3n's clippable linears), applied around each product. The processor feeds 2·pixel − 1 (mean and std 0.5 here), resizes to the
        // largest image within 280 tokens (280·3²·16² pixels) and frames the rows with <|image> / <image|>. E2B / E4B files carry the gemma4a audio
        // conformer too (#1337, AudioKeys).
        ["gemma4v"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 280L * 9 * 256, RopeBase: 100f, NormType: "rms", AxialPositions: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.std_bias"] = "vision.std_bias",
                ["v.std_scale"] = "vision.std_scale",
                ["mm.input_projection.weight"] = "vision.merger.out.weight",
            },
            Extra: new Dictionary<string, object>
            {
                ["merger.pool"] = true, ["standardize"] = true, ["position_embedding.axial"] = true, ["rope.layout"] = "split", ["attention.scale"] = 1f,
                ["attention.qk_norm"] = true, ["attention.v_norm"] = true, ["norm.placement"] = "sandwich", ["resize.mode"] = "fit_budget",
                ["spatial_merge_size"] = 3, ["image_token"] = "<|image|>", ["image_begin_token"] = "<|image>", ["image_end_token"] = "<image|>",
                ["image_mean"] = new[] { 0.5f, 0.5f, 0.5f }, ["image_std"] = new[] { 0.5f, 0.5f, 0.5f },
            }),
        // Gemma 4 unified (gemma4uv, Google's gemma-4-*-qat-q4_0-gguf mmproj; llama.cpp's clip_graph_gemma4uv): no transformer blocks. The 48×48
        // patches (patch_size 16 times the pooling kernel 3) of the pixels in [0, 1] (mean 0, std 1 in the file) are LayerNormed (v.patch_norm.1),
        // embedded (v.patch_embd, a linear map with bias in (channel, row, column) order), LayerNormed (v.patch_norm.2), given the two axial
        // position tables and LayerNormed again (v.patch_norm.3); the three LayerNorms are torch's default (eps 1e-5). Then a weightless RMS norm
        // (eps 1e-6, the file's) and mm.input_projection. Resize as gemma4v (280 tokens of 48² pixels), the same prompt frame; the image rows attend to each
        // other in the sliding-window layers (llama.cpp's mtmd_decode_use_non_causal for every gemma4uv model). The file's audio half (gemma4ua:
        // mm.a.input_projection) is the encoder-free waveform-frames audio tower (#882, AudioKeys).
        ["gemma4uv"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, AxialPositions: true, DefaultMerge: 1,
            MaxTokens: 280, PatchScale: 3,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.patch_norm.1.weight"] = "vision.patch_input_norm.weight",
                ["v.patch_norm.1.bias"] = "vision.patch_input_norm.bias",
                ["v.patch_norm.2.weight"] = "vision.patch_norm.weight",
                ["v.patch_norm.2.bias"] = "vision.patch_norm.bias",
                ["v.patch_norm.3.weight"] = "vision.pre_norm.weight",
                ["v.patch_norm.3.bias"] = "vision.pre_norm.bias",
                ["mm.input_projection.weight"] = "vision.merger.out.weight",
                ["mm.a.input_projection.weight"] = "audio.projector.weight",
            },
            Extra: new Dictionary<string, object>
            {
                ["norm_eps"] = 1e-5f, ["merger.norm_eps"] = 1e-6f, ["merger.pool"] = true, ["merger.pool.scale"] = "mean",
                ["position_embedding.axial"] = true, ["resize.mode"] = "fit_budget", ["spatial_merge_size"] = 1, ["image_token"] = "<|image|>",
                ["image_begin_token"] = "<|image>", ["image_end_token"] = "<image|>", ["image_attention"] = "bidirectional_sliding",
            }),
        // Gemma 3: SigLIP tower on a fixed 896² image (bilinear resize), trunk post-norm v.post_ln, 4×4 average pooling, the soft-embedding RMS
        // norm mm.soft_emb_norm (the converter already added Gemma's 1) and mm.input_projection (stored [vision, text], transposed by Transform).
        // The prompt frames the 256 rows with <start_of_image> / <end_of_image>; the chat template's <start_of_image> is the placeholder.
        // The language model attends bidirectionally over an image's rows (transformers' token_type_ids mask, llama.cpp's non-causal image batch).
        ["gemma3"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, DefaultMerge: 4, FixedSize: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["v.post_ln.bias"] = "vision.post_norm.bias",
                ["mm.soft_emb_norm.weight"] = "vision.merger.pool_norm.weight",
                ["mm.input_projection.weight"] = "vision.merger.out.weight",
            },
            Extra: new Dictionary<string, object>
            {
                ["merger.pool"] = true, ["merger.pool.scale"] = "mean", ["resize.filter"] = "bilinear", ["image_token"] = "<start_of_image>",
                ["image_begin_token"] = "<start_of_image>", ["image_end_token"] = "<end_of_image>", ["image_attention"] = "bidirectional",
                ["resize.pass_order"] = "pillow",
            }),
        // Idefics3 / SmolVLM: SigLIP tower, trunk post-norm v.post_ln, pixel shuffle (clip.vision.projector.scale_factor) and the linear
        // mm.model.fc; images are cut into tiles of clip.vision.image_size after a Lanczos resize to clip.vision.preproc_image_size (default
        // 4·image_size, SmolVLM's longest edge), the overview last; prompt layout of the Idefics3 processor.
        ["idefics3"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, Tiled: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["v.post_ln.bias"] = "vision.post_norm.bias",
                ["mm.model.fc.weight"] = "vision.merger.out.weight",
            },
            Extra: new Dictionary<string, object>
            {
                ["resize.filter"] = "lanczos", ["image_token"] = "<image>", ["image_begin_token"] = "<fake_token_around_image>",
                ["tile.layout"] = "idefics3", ["tile.global_token"] = "<global-img>", ["resize.pass_order"] = "pillow",
            }),
        // LFM2-VL: SigLIP 2 NaFlex tower (the 16×16 position grid resampled to every view with PyTorch's antialiased bilinear interpolate),
        // trunk post-norm v.post_ln, pixel unshuffle (clip.vision.projector.scale_factor), LayerNorm mm.input_norm (eps 1e-5) and the exact-GELU MLP
        // mm.1 / mm.2 (transformers' "gelu"; llama.cpp runs the tanh form). The trunk's GELU is gelu_pytorch_tanh, whatever clip.use_gelu says.
        ["lfm2"] = new("hybrid", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, Lfm2Tiles: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["v.post_ln.bias"] = "vision.post_norm.bias",
                ["mm.input_norm.weight"] = "vision.merger.merged_norm.weight",
                ["mm.input_norm.bias"] = "vision.merger.merged_norm.bias",
                ["mm.1.weight"] = "vision.merger.up.weight",
                ["mm.1.bias"] = "vision.merger.up.bias",
                ["mm.2.weight"] = "vision.merger.down.weight",
                ["mm.2.bias"] = "vision.merger.down.bias",
            },
            Extra: new Dictionary<string, object>
            {
                ["merger.norm_eps"] = 1e-5f, ["position_embedding.interpolation"] = "bilinear_antialias", ["image_token"] = "<image>",
                ["image_begin_token"] = "<|image_start|>", ["image_end_token"] = "<|image_end|>", ["tile.layout"] = "lfm2",
                ["tile.global_token"] = "<|img_thumbnail|>",
            }),
        // LFM3-VL: two patchifier kernels (a still image fills both slices), the RMS norm v.embedding_norm, no position table; layers are gated
        // depthwise-convolution blocks (v.blk.i.conv2d_*) or grouped-query attention with per-head q/k RMS norms and the Qwen2-VL 2-D rope (base 1e6);
        // gated SiLU MLP, no trunk post-norm; the projector mm.input_norm (LayerNorm, eps 1e-6, per patch) → 2×2 merge → mm.0 → exact GELU → mm.2.
        // The chat template frames the image placeholder <|image|> with <|vision_start|> / <|vision_end|> itself.
        ["lfm3vl"] = new("hybrid", TemporalPatchSize: 2, MinPixels: 65536, MaxPixels: 16777216, RopeBase: 1000000f, DefaultActivation: "silu", NormType: "rms",
            LearnedPositions: false,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.embedding_norm.weight"] = "vision.patch_norm.weight",
                ["mm.input_norm.weight"] = "vision.merger.norm.weight",
                ["mm.input_norm.bias"] = "vision.merger.norm.bias",
            },
            Extra: new Dictionary<string, object> { ["merger.norm_eps"] = 1e-6f, ["merger.norm.type"] = "layer", ["image_token"] = "<|image|>" }),
        // Pixtral / Mistral Small 3.1 / Ministral 3: patch convolution without bias, RMS pre-norm v.pre_ln, RMS-norm blocks with the gated SiLU
        // MLP and llama.cpp's interleaved 2-D rope (base 10000, the converter permutes HF's q/k rows), no position table, no trunk post-norm;
        // with clip.vision.spatial_merge_size (Mistral 3) the RMS norm mm.input_norm per patch and the m×m merger mm.patch_merger (no bias),
        // then the LLaVA projector mm.1 → GELU → mm.2. The [IMG_BREAK] embedding v.token_embd.img_break follows every image row but the last,
        // [IMG_END] ends the image; images are resized (bicubic) within 8..1024 merged tokens as llama.cpp does.
        ["pixtral"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 10000f, DefaultActivation: "silu", NormType: "rms",
            LearnedPositions: false, DefaultMerge: 1, MinTokens: 8, MaxTokens: 1024, ProjectorWidth: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.pre_ln.weight"] = "vision.patch_norm.weight",
                ["mm.input_norm.weight"] = "vision.merger.norm.weight",
                ["mm.patch_merger.weight"] = "vision.merger.downsample.weight",
                ["mm.1.weight"] = "vision.merger.up.weight",
                ["mm.1.bias"] = "vision.merger.up.bias",
                ["v.token_embd.img_break"] = "vision.merger.row_separator",
            },
            Extra: new Dictionary<string, object>
            {
                ["rope.layout"] = "interleaved", ["merger.row_separator"] = true, ["merger.row_separator.last"] = false, ["image_token"] = "[IMG]",
                ["image_end_token"] = "[IMG_END]",
            }),
        // InternVL 2.5 / 3 / 3.5 (InternViT-300M / -6B): patch convolution with bias, the class row v.class_embd (row 0 of v.position_embd), pre-norm
        // blocks with layer scales ls1 / ls2 and exact GELU, no trunk post-norm; the class rows are dropped, then pixel shuffle by
        // clip.vision.projector.scale_factor and the projector mm.model.mlp.0 (LayerNorm, eps 1e-5) → mm.model.mlp.1 → GELU → mm.model.mlp.3.
        // Bicubic resize to the tile grid and the thumbnail as the model's dynamic_preprocess (PIL, Pillow 11+'s pass order); the prompt frames all rows
        // with <img> / </img>.
        ["internvl"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, ExactGelu: true, InternVlTiles: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.class_embd"] = "vision.class_embedding",
                ["mm.model.mlp.0.weight"] = "vision.merger.merged_norm.weight",
                ["mm.model.mlp.0.bias"] = "vision.merger.merged_norm.bias",
                ["mm.model.mlp.1.weight"] = "vision.merger.up.weight",
                ["mm.model.mlp.1.bias"] = "vision.merger.up.bias",
                ["mm.model.mlp.3.weight"] = "vision.merger.down.weight",
                ["mm.model.mlp.3.bias"] = "vision.merger.down.bias",
            },
            Extra: new Dictionary<string, object>
            {
                ["class_token"] = true, ["merger.norm_eps"] = 1e-5f, ["merger.norm.type"] = "layer", ["tile.layout"] = "internvl", ["resize.pass_order"] = "pillow",
                ["image_token"] = "<IMG_CONTEXT>", ["image_begin_token"] = "<img>", ["image_end_token"] = "</img>",
            }),
        // MiniCPM-V 4.6: SigLIP tower (gelu_pytorch_tanh) with the 70×70 position grid read by NaViT buckets, the ViT merger
        // (v.vit_merger.*: window attention, then the 2×2 downsample MLP with GELU-tanh) after layer wa_layer_indexes[0], post-norm v.post_ln and the
        // final DownsampleMLP mm.input_norm (LayerNorm over the 2×2 merged row) → mm.up → exact GELU → mm.down. Bicubic resizes (PIL, Pillow 11+'s
        // pass order) of the overview and the slice grid; the text model is Qwen3.5 with plain positions for every row.
        // The older MiniCPM-V releases (2.5, 2.6, 4.0, 4.5, MiniCPM-o 2.6 / 4.5; projector type "resampler", PROJECTOR_TYPE_MINICPMV): the same
        // SigLIP / Idefics2 tower with NaViT buckets and its post-norm v.post_ln, then the perceiver resampler (64 or 96 learned queries per view, d_head
        // 128) on llava-uhd slices of 14-pixel multiples; the text model is a plain decoder (Llama 3, Qwen2, MiniCPM 4, Qwen3).
        ["resampler"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, DefaultMerge: 1, MiniCpmVSlices: true, Resampler: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["v.post_ln.bias"] = "vision.post_norm.bias",
                ["resampler.query"] = "vision.resampler.query",
                ["resampler.kv.weight"] = "vision.resampler.kv_proj.weight",
                ["resampler.ln_q.weight"] = "vision.resampler.q_norm.weight",
                ["resampler.ln_q.bias"] = "vision.resampler.q_norm.bias",
                ["resampler.ln_kv.weight"] = "vision.resampler.kv_norm.weight",
                ["resampler.ln_kv.bias"] = "vision.resampler.kv_norm.bias",
                ["resampler.ln_post.weight"] = "vision.resampler.post_norm.weight",
                ["resampler.ln_post.bias"] = "vision.resampler.post_norm.bias",
                ["resampler.attn.q.weight"] = "vision.resampler.attention.q.weight",
                ["resampler.attn.q.bias"] = "vision.resampler.attention.q.bias",
                ["resampler.attn.k.weight"] = "vision.resampler.attention.k.weight",
                ["resampler.attn.k.bias"] = "vision.resampler.attention.k.bias",
                ["resampler.attn.v.weight"] = "vision.resampler.attention.v.weight",
                ["resampler.attn.v.bias"] = "vision.resampler.attention.v.bias",
                ["resampler.attn.out.weight"] = "vision.resampler.attention.o.weight",
                ["resampler.attn.out.bias"] = "vision.resampler.attention.o.bias",
                ["resampler.proj.weight"] = "vision.resampler.proj.weight",
                // The converter's 70×70 sincos table of the keys; the graph computes the per-view embedding itself.
                ["resampler.pos_embed_k"] = UnusedWeight,
            },
            Extra: new Dictionary<string, object>
            {
                ["position_embedding.interpolation"] = "bucket", ["tile.layout"] = "minicpmv", ["tile.min_tiles"] = 1, ["resize.pass_order"] = "pillow",
                ["image_token"] = "<unk>", ["image_begin_token"] = "<image>", ["image_end_token"] = "</image>",
            }),
        ["minicpmv4_6"] = MiniCpmV(canvas: false),
        // MiniCPM-V 4.7: the 4.6 tower; the overview and the slices share one canvas of M-RoPE positions (image_positions canvas). The text GGUF's
        // rope.section_order zyxt is llama.cpp's slot order for that canvas (its time in slot z); the engine writes the positions per axis itself.
        // v.tok_embd_sep holds the text model's embeddings of </image>, <slice>, </slice> and "\n", which llama.cpp's graph appends after the tiles;
        // the engine writes those tokens into the prompt instead.
        ["minicpmv4_7"] = MiniCpmV(canvas: true),
        // Llama 4 (Scout / Maverick): the unfold patch embedding (a linear map without bias, stored like a convolution kernel), the class row
        // v.class_embd appended after every tile's patches (its position row is the last of v.position_embd), the LayerNorm v.pre_ln over all rows,
        // pre-norm LayerNorm blocks with exact GELU and the pairwise 2-D rope (columns on the first half of the head, patches 1-based,
        // the class row at the origin), v.post_ln, the class rows dropped, pixel shuffle by clip.vision.projector.scale_factor and the adapter mm.model.mlp.1 →
        // GELU → mm.model.mlp.2 → GELU (no biases) before the projector mm.model.fc. Tiles of image_size (Llama4ImageProcessor: best-fit canvas of
        // at most 16 tiles, bilinear, black padding, then the global view; pixels rescaled and normalized in bfloat16); the prompt is Llama4Processor's.
        // llama.cpp HEAD's converter writes the blocks' post_attention_layernorm as attn_post_norm (gemma4's name for that HF tensor) instead of ln2.
        ["llama4"] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 10000f, ExactGelu: true, Llama4Tiles: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.class_embd"] = "vision.class_embedding",
                ["v.pre_ln.weight"] = "vision.pre_norm.weight",
                ["v.pre_ln.bias"] = "vision.pre_norm.bias",
                ["mm.model.mlp.1.weight"] = "vision.merger.up.weight",
                ["mm.model.mlp.2.weight"] = "vision.merger.down.weight",
                ["mm.model.fc.weight"] = "vision.merger.out.weight",
            },
            Extra: new Dictionary<string, object>
            {
                ["class_token"] = true, ["rope.layout"] = "pairwise", ["merger.down_activation"] = true,
                ["tile.layout"] = "llama4", ["tile.min_tiles"] = 1, ["resize.filter"] = "bilinear", ["normalize.bfloat16"] = true,
                ["image_token"] = "<|image|>", ["image_begin_token"] = "<|image_start|>", ["image_end_token"] = "<|image_end|>",
                ["tile.global_token"] = "<|image|>",
            }),
        // Inkling 2 (Mini / Small): a ViT with the class row v.class_embd + v.class_position_embd in front of the patches, the learned 32×32 position
        // grid resampled half-pixel bilinearly, the LayerNorm v.pre_ln over every trunk row, pre-norm blocks with layer scales ls1 / ls2 and exact GELU,
        // rotate_pairwise 2-D rope (columns first, base 10000; the class row at the origin, patches 1-based), no trunk post-norm; the class row is dropped,
        // then the 2×2 merge and the bias-free MLP mm.1 → exact GELU → mm.2. Images are not resized, only padded to whole merge units with pixel value
        // −1 (llama.cpp resizes images above 4096 tokens); the chat template writes <|content_image|> before the placeholder itself.
        // llama.cpp runs the exact GELU whatever clip.use_gelu says (files without the key exist).
        ["inkling2v"] = new("block_residual_decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 10000f, DefaultActivation: "gelu", ExactGelu: true,
            MinTokens: 1, MaxTokens: 4096,
            ProjectorWidth: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.class_embd"] = "vision.class_embedding",
                ["v.class_position_embd.weight"] = "vision.class_position_embedding",
                ["v.pre_ln.weight"] = "vision.pre_norm.weight",
                ["v.pre_ln.bias"] = "vision.pre_norm.bias",
                ["mm.1.weight"] = "vision.merger.up.weight",
                ["mm.1.bias"] = "vision.merger.up.bias",
            },
            Extra: new Dictionary<string, object>
            {
                ["class_token"] = true, ["rope.layout"] = "pairwise", ["position_embedding.interpolation"] = "bilinear_half_pixel", ["resize.mode"] = "pad",
                ["resize.pad_value"] = -1f, ["image_token"] = "<|unused_200054|>",
            }),
        // Kimi-VL (MoonViT): patch convolution with bias, the learned 64×64 position grid (flattened by the converter) resampled bicubically as
        // F.interpolate, LayerNorm blocks with the GELU-tanh MLP and MoonViT's complex 2-D rope (llama.cpp's converter leaves q / k in their
        // original row order: pairs alternate column, row), the trunk norm v.post_ln, then the LayerNorm mm.input_norm per patch (eps 1e-5), the 2×2
        // merge and mm.1 → exact GELU → mm.2. Images are scaled down to at most 4096 patches (in_token_limit, PIL bicubic) and padded with black
        // to whole merge units, as KimiVLImageProcessor does; the chat template frames <|media_pad|> with <|media_start|>image<|media_content|> …
        // <|media_end|> itself. llama.cpp runs this tower with the q / k rows unpermuted, an antialiased bilinear position grid and the tanh GELU.
        ["kimivl"] = new("latent_decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 4096L * 14 * 14, RopeBase: 10000f,
            Names: KimiNames(), Extra: KimiExtra("alternating", "bicubic")),
        // Kimi K2.5 (MoonViT3d on still images): the Kimi-VL tower with the converter's q / k permutation (rope.layout pairwise) and the position
        // grid stored as [H, W, hidden]; the processor's navit resize within clip.vision.image_max_pixels (in_patch_limit patches) and 512 patches per side.
        ["kimik25"] = new("latent_decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 16384L * 14 * 14, RopeBase: 10000f,
            Names: KimiNames(), Extra: KimiExtra("pairwise", "bicubic")),
        // Kimi K3.1: the K2.5 tower with RMS norms and no biases, attention head_count·head_dim wide (clip.vision.attention.head_dim), a bilinear
        // (half-pixel) position grid and patchmergerv2: the 2×2 merge, mm.1 → exact GELU → mm.2 (no biases), then the RMS norm mm.post_norm
        // (eps 1e-5). No public modeling code: the reference is llama.cpp. Prompt (kimi_k3_processor.py, llama.cpp's has_prompt_img_size): the
        // template's plain-text <|kimi_image_placeholder|> becomes <|media_begin|>image WxH<|media_content|>, the rows, <|media_end|>, WxH the
        // original image size.
        ["kimik31"] = new("latent_decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 65536L * 14 * 14, RopeBase: 10000f, NormType: "rms",
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["mm.1.weight"] = "vision.merger.up.weight",
                ["mm.post_norm.weight"] = "vision.merger.out_norm.weight",
            },
            Extra: new Dictionary<string, object>(KimiExtra("pairwise", "bilinear_half_pixel"))
            {
                ["image_placeholder"] = "<|kimi_image_placeholder|>", ["image_prompt"] = "kimi_k31",
            }),
        [DeepseekOcr] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, DefaultActivation: "quick_gelu"),
        [DeepseekOcr2] = new("decoder", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, DefaultActivation: "silu"),
    };

    // Kimi-VL / K2.5: the trunk norm and the Qwen2-VL-style merger (LayerNorm per patch, up, down).
    /// <summary>The MiniCPM-V 4.6 / 4.7 projector (<paramref name="canvas"/>: 4.7's canvas positions).</summary>
    private static Projector MiniCpmV(bool canvas)
        => new("qwen3_5", TemporalPatchSize: 1, MinPixels: 0, MaxPixels: 0, RopeBase: 0f, DefaultMerge: 4, MiniCpmVSlices: true,
            Names: new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["v.post_ln.weight"] = "vision.post_norm.weight",
                ["v.post_ln.bias"] = "vision.post_norm.bias",
                ["mm.input_norm.weight"] = "vision.merger.merged_norm.weight",
                ["mm.input_norm.bias"] = "vision.merger.merged_norm.bias",
                ["mm.up.weight"] = "vision.merger.up.weight",
                ["mm.up.bias"] = "vision.merger.up.bias",
                ["mm.down.weight"] = "vision.merger.down.weight",
                ["mm.down.bias"] = "vision.merger.down.bias",
                ["v.vit_merger.ln1.weight"] = "vision.vit_merger.input_norm.weight",
                ["v.vit_merger.ln1.bias"] = "vision.vit_merger.input_norm.bias",
                ["v.vit_merger.attn_q.weight"] = "vision.vit_merger.attention.q.weight",
                ["v.vit_merger.attn_q.bias"] = "vision.vit_merger.attention.q.bias",
                ["v.vit_merger.attn_k.weight"] = "vision.vit_merger.attention.k.weight",
                ["v.vit_merger.attn_k.bias"] = "vision.vit_merger.attention.k.bias",
                ["v.vit_merger.attn_v.weight"] = "vision.vit_merger.attention.v.weight",
                ["v.vit_merger.attn_v.bias"] = "vision.vit_merger.attention.v.bias",
                ["v.vit_merger.attn_out.weight"] = "vision.vit_merger.attention.o.weight",
                ["v.vit_merger.attn_out.bias"] = "vision.vit_merger.attention.o.bias",
                ["v.vit_merger.ds_ln.weight"] = "vision.vit_merger.merged_norm.weight",
                ["v.vit_merger.ds_ln.bias"] = "vision.vit_merger.merged_norm.bias",
                ["v.vit_merger.ds_ffn_up.weight"] = "vision.vit_merger.up.weight",
                ["v.vit_merger.ds_ffn_up.bias"] = "vision.vit_merger.up.bias",
                ["v.vit_merger.ds_ffn_down.weight"] = "vision.vit_merger.down.weight",
                ["v.vit_merger.ds_ffn_down.bias"] = "vision.vit_merger.down.bias",
                ["v.tok_embd_sep"] = UnusedWeight,
            },
            Extra: new Dictionary<string, object>
            {
                ["position_embedding.interpolation"] = "bucket", ["tile.layout"] = "minicpmv", ["tile.min_tiles"] = 1, ["resize.pass_order"] = "pillow",
                ["image_token"] = "<|image_pad|>", ["image_begin_token"] = "<image>", ["image_end_token"] = "</image>",
                ["image_positions"] = canvas ? "canvas" : "mrope",
            });

    private static Dictionary<string, string> KimiNames() => new(StringComparer.Ordinal)
    {
        ["v.post_ln.weight"] = "vision.post_norm.weight",
        ["v.post_ln.bias"] = "vision.post_norm.bias",
        ["mm.input_norm.weight"] = "vision.merger.norm.weight",
        ["mm.input_norm.bias"] = "vision.merger.norm.bias",
        ["mm.1.weight"] = "vision.merger.up.weight",
        ["mm.1.bias"] = "vision.merger.up.bias",
    };

    // MoonViT's processor (navit resize with PIL bicubic, black padding) and prompt placeholder, the merger norms' epsilon 1e-5.
    private static Dictionary<string, object> KimiExtra(string ropeLayout, string interpolation) => new()
    {
        ["rope.layout"] = ropeLayout, ["position_embedding.interpolation"] = interpolation, ["resize.mode"] = "navit", ["resize.pass_order"] = "pillow",
        ["merger.norm_eps"] = 1e-5f, ["image_token"] = "<|media_pad|>",
    };

    // Placeholder name of a projector tensor the tower never reads (dropped by Transform).
    private const string UnusedWeight = "vision.unused";

    private static Projector Find(GgufMetadataView g)
    {
        // Current converters write the type under clip.vision (Gemma 4), older ones as clip.projector_type.
        string type = (g.Raw("projector_type") ?? g.Raw("vision.projector_type")) as string ?? throw new InvalidDataException("clip GGUF: missing clip.projector_type.");
        return s_projectors.TryGetValue(type, out var p) ? p
            : throw new NotSupportedException($"clip GGUF projector type '{type}' is not supported (supported: {string.Join(", ", s_projectors.Keys)}).");
    }

    /// <inheritdoc/>
    public string ResolveArchitecture(GgufMetadataView g) => DeepstackLayers(g).Length > 0 ? DeepstackArchitecture : Find(g).Architecture;

    /// <summary>Text architecture of towers with DeepStack layers (Qwen3-VL: Qwen3 with M-RoPE, the generic decoder).</summary>
    private const string DeepstackArchitecture = "decoder";

    private static int[] DeepstackLayers(GgufMetadataView g) => g.Raw("vision.is_deepstack_layers") is Array flags
        ? Enumerable.Range(0, flags.Length).Where(i => Convert.ToBoolean(flags.GetValue(i))).ToArray()
        : [];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        var p = Find(g);
        string a = ResolveArchitecture(g) + ".vision.";
        if (IsDeepseekOcr(g))
        {
            return DeepseekOcrHyperParameters(g, a);
        }

        int patch = g.Int("vision.patch_size") * p.PatchScale;
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = g.Int("vision.block_count"),
            [a + "hidden_size"] = g.Int("vision.embedding_length"),
            [a + "ffn_hidden_size"] = g.Int("vision.feed_forward_length"),
            // Towers without blocks (Gemma 4 unified) store 0 heads; one keeps the parameters valid.
            [a + "head_count"] = Math.Max(1, g.Int("vision.attention.head_count")),
            [a + "norm_eps"] = g.Float("vision.attention.layer_norm_epsilon", 1e-6f),
            // ggml's GELU is the tanh approximation.
            [a + "activation"] = g.Raw("use_silu") is true ? "silu" : g.Raw("use_gelu") is true ? (p.ExactGelu ? "gelu" : "gelu_tanh") : p.DefaultActivation,
            [a + "norm.type"] = p.NormType,
            [a + "patch_size"] = patch,
            [a + "temporal_patch_size"] = p.TemporalPatchSize,
            [a + "in_channels"] = 3,
            [a + "spatial_merge_size"] = g.Int("vision.spatial_merge_size", g.Int("vision.projector.scale_factor", p.DefaultMerge)),
            // The learned position grid is (image_size / patch_size)² entries.
            // The learned position grid is (image_size / patch_size)² entries; PaddleOCR files store sqrt(max_pixels) as image_size, so the
            // tensor's row count is taken when the file has it.
            [a + "position_embedding_count"] = !p.LearnedPositions ? 0
                // Gemma 4's two tables [2, rows, hidden] and InternVL's [1, rows, hidden] are rank 3, as is Kimi K2.5's grid [H, W, hidden].
                : g.Tensor("v.position_embd.weight") is { } pos ? (int)(pos.Shape.Rank != 3 ? pos.Shape[0].Fixed : p.AxialPositions ? pos.Shape[1].Fixed
                    : pos.Shape[0].Fixed * pos.Shape[1].Fixed) : (int)Math.Pow(g.Int("vision.image_size") / patch, 2),
            [a + "rope.base"] = p.RopeBase,
            [a + "out_hidden_size"] = p.ProjectorWidth && g.Tensor("mm.2.weight") is { } projector ? (int)projector.Shape[0].Fixed : g.Int("vision.projection_dim"),
            [a + "min_pixels"] = Pixels(g, "min_pixels") ?? p.MinPixels,
            [a + "max_pixels"] = Pixels(g, "max_pixels") ?? p.MaxPixels,
        };
        if (g.Has("vision.attention.head_dim"))
        {
            md[a + "head_dim"] = g.Int("vision.attention.head_dim");
        }

        if (DeepstackLayers(g) is { Length: > 0 } deepstack)
        {
            md[a + "deepstack_layers"] = deepstack;
        }

        if (g.Has("vision.n_wa_pattern") && g.Int("vision.n_wa_pattern") is int pattern and > 0)
        {
            // Windows of window_size pixels (default 112, the Qwen2.5-VL value); layers il with (il + 1) % pattern == 0 attend to the whole image.
            int windowPixels = g.Has("vision.window_size") ? g.Int("vision.window_size") : 112;
            md[a + "attention.window"] = windowPixels / patch / g.Int("vision.spatial_merge_size", 2);
            md[a + "attention.full_layers"] = Enumerable.Range(0, g.Int("vision.block_count")).Where(il => (il + 1) % pattern == 0).ToArray();
        }


        if (g.Raw("vision.image_mean") is Array mean)
        {
            md[a + "image_mean"] = ToFloats(mean);
        }

        if (g.Raw("vision.image_std") is Array std)
        {
            md[a + "image_std"] = ToFloats(std);
        }

        // The merger activation is the trunk's (GLM-4V's gated SiLU projector); the Qwen and PaddleOCR mergers use the exact GELU.
        md[a + "merger.activation"] = p.Names?.ContainsKey("mm.gate.weight") == true ? md[a + "activation"] : "gelu";
        if (p.Tiled)
        {
            int tile = g.Int("vision.image_size");
            md[a + "tile_size"] = tile;
            md[a + "resize.longest_edge"] = g.Int("vision.preproc_image_size", 4 * tile);
        }

        if (p.Lfm2Tiles)
        {
            // llama.cpp's defaults for files converted before the tiling keys (LFM2.5-VL's processor_config.json) and its token bounds 64..256;
            // older files have no resize algorithm either and llama.cpp then resizes bilinearly.
            long unit = (long)patch * patch * (int)md[a + "spatial_merge_size"] * (int)md[a + "spatial_merge_size"];
            md[a + "tile_size"] = g.Int("vision.preproc_tile_size", 512);
            md[a + "tile.min_tiles"] = g.Int("vision.preproc_min_tiles", 2);
            md[a + "tile.max_tiles"] = g.Int("vision.preproc_max_tiles", 10);
            md[a + "tile.max_pixels_tolerance"] = g.Float("vision.preproc_max_pixels_tolerance", 2f);
            md[a + "min_pixels"] = 64 * unit;
            md[a + "max_pixels"] = 256 * unit;
            md[a + "resize.filter"] = g.Raw("vision.image_resize_algo") as string ?? "bilinear";
        }

        if (p.InternVlTiles)
        {
            md[a + "tile_size"] = g.Int("vision.image_size");
            md[a + "tile.min_tiles"] = g.Int("vision.preproc_min_tiles", 1);
            md[a + "tile.max_tiles"] = g.Int("vision.preproc_max_tiles", 12);
            md[a + "position_embedding_count"] = (int)md[a + "position_embedding_count"] - 1;   // row 0 is the class token's
            if (g.Tensor("v.blk.0.ln1.bias") is null)
            {
                md[a + "norm.type"] = "rms";   // InternViT-6B
            }

            if (g.Tensor("v.blk.0.attn_q_norm.weight") is not null)
            {
                md[a + "attention.qk_norm"] = true;
            }
        }

        if (ReferenceEquals(p, s_projectors["lfm3vl"]))
        {
            // Convolution layers are the blocks with conv2d_in_proj; the attention layers share their key / value heads and norm each head's q / k.
            int blocks = g.Int("vision.block_count");
            var conv = Enumerable.Range(0, blocks).Where(il => g.Tensor($"v.blk.{il}.conv2d_in_proj.weight") is not null).ToArray();
            md[a + "conv_layers"] = conv;
            md[a + "head_count_kv"] = g.Int("vision.attention.head_count_kv", g.Int("vision.attention.head_count"));
            if (Enumerable.Range(0, blocks).Any(il => g.Tensor($"v.blk.{il}.attn_q_norm.weight") is not null))
            {
                md[a + "attention.qk_norm"] = true;
            }

            if (g.Raw("vision.image_resize_algo") is string algo)
            {
                md[a + "resize.filter"] = algo;
            }
        }

        if (p.Llama4Tiles)
        {
            md[a + "tile_size"] = g.Int("vision.image_size");
            md[a + "tile.max_tiles"] = g.Int("vision.preproc_max_tiles", 16);
            md[a + "position_embedding_count"] = (int)md[a + "position_embedding_count"] - 1;   // the last row is the class token's
        }

        if (p.MiniCpmVSlices)
        {
            md[a + "tile_size"] = g.Int("vision.image_size");
            md[a + "tile.max_tiles"] = g.Int("vision.max_slice_nums", 9);
            if (p.Resampler)
            {
                md[a + "resampler.queries"] = (int)(g.Tensor("resampler.query") ?? throw new InvalidDataException("clip GGUF: the resampler has no resampler.query.")).Shape[0].Fixed;
                md[a + "out_hidden_size"] = (int)(g.Tensor("resampler.proj.weight") ?? throw new InvalidDataException("clip GGUF: the resampler has no resampler.proj.weight.")).Shape[0].Fixed;
                // llama.cpp's default version 2 (MiniCPM-Llama3-V 2.5): no image id, all slices in one <slice> block.
                int version = g.Has("minicpmv_version") ? g.Int("minicpmv_version") : 2;
                if (version < 2)
                {
                    throw new NotSupportedException($"clip GGUF: MiniCPM-V version {version} (MiniCPM-V 2.0) is not supported; the resampler covers MiniCPM-Llama3-V 2.5 and later.");
                }

                bool v25 = version == 2;
                md[a + "tile.image_id"] = !v25;
                md[a + "tile.slice_frame"] = v25 ? "image" : "slice";
                // minicpmv-surgery.py divides resampler.proj by the text model's scale_emb (MiniCPM-V 4.0), as llama.cpp scales image rows too.
                md[a + "embeddings.text_scaled"] = true;
            }
            else if ((int)md[a + "spatial_merge_size"] == 4)
            {
                md[a + "vit_merger.layer"] = g.Raw("vision.wa_layer_indexes") is Array layers && layers.Length > 0 ? Convert.ToInt32(layers.GetValue(0)) : 6;
            }
        }

        if (p.MaxTokens > 0)
        {
            long unit = (long)patch * patch * (int)md[a + "spatial_merge_size"] * (int)md[a + "spatial_merge_size"];
            md[a + "min_pixels"] = Pixels(g, "min_pixels") ?? p.MinTokens * unit;
            md[a + "max_pixels"] = Pixels(g, "max_pixels") ?? p.MaxTokens * unit;
        }

        if (p.ClassToken || p.FixedSize)
        {
            int side = g.Int("vision.image_size");
            if (p.ClassToken)
            {
                md[a + "position_embedding_count"] = (int)md[a + "position_embedding_count"] - 1;   // row 0 is the class token's
            }

            md[a + "image_size"] = side;
            md[a + "min_pixels"] = (long)side * side;
            md[a + "max_pixels"] = (long)side * side;
        }

        foreach (var (key, value) in p.Extra ?? new Dictionary<string, object>())
        {
            md[a + key] = value;
        }

        if (ReferenceEquals(p, s_projectors["glm4v"]) && g.Tensor("v.position_embd.weight") is null)
        {
            // GLM-OCR's tower (ggml-org/GLM-OCR-GGUF; HF glm_ocr_vision): no learned position grid nor patch norm, per-head RMS norms of the
            // queries and keys (v.blk.N.attn_{q,k}_norm), as Glm4vVisionHfMapping's OCR branch.
            md[a + "position_embedding_count"] = 0;
            md.Remove(a + "position_embedding.interpolation");
            if (g.Tensor("v.blk.0.attn_q_norm.weight") is not null)
            {
                md[a + "attention.qk_norm"] = true;
            }
        }

        if (p.Resampler && md[a + "tile.slice_frame"] is "image")
        {
            // MiniCPM-Llama3-V 2.5's remote code packs each view into one row of patches, so its Idefics2 tower reads the position grid's first
            // row (llama.cpp reads 2-D buckets, as the later releases do).
            md[a + "position_embedding.interpolation"] = "bucket_row";
        }

        if (ReferenceEquals(p, s_projectors["gemma4v"]) && (int)md[a + "out_hidden_size"] is not (1536 or 2560))
        {
            // Gemma 4's image rows attend to each other in the sliding-window layers (transformers' use_bidirectional_attention "vision",
            // llama.cpp's mtmd_decode_use_non_causal with LLAMA_NON_CAUSAL_TYPE_SWA_ONLY), except E2B (width 1536) and E4B (2560), which stay causal.
            md[a + "image_attention"] = "bidirectional_sliding";
        }

        if (ReferenceEquals(p, s_projectors["gemma4v"]) && (g.Tensor("v.std_bias") is null || g.Tensor("v.std_scale") is null))
        {
            // E2B / E4B store no standardization (llama.cpp's gemma4v graph skips it without v.std_bias / v.std_scale; the HF model has
            // standardize false there): the pooled rows go to the RMS norm as they are.
            md[a + "standardize"] = false;
        }

        AudioKeys(g, ResolveArchitecture(g) + ".audio.", md);
        return md;
    }

    /// <summary>
    /// The audio half of a vision mmproj (<c>clip.has_audio_encoder</c>): Gemma 4 unified's <c>gemma4ua</c> (llama.cpp's <c>mtmd_graph_gemma4ua</c>, no
    /// encoder): the 16 kHz waveform in frames of 640 samples (40 ms; llama.cpp reuses <c>n_mel_bins</c> for the frame size and ignores the file's 128),
    /// a weightless RMS norm (eps 1e-6, hard-coded by llama.cpp as for gemma4a) and <c>mm.a.input_projection</c>, one row per frame. The prompt frames a
    /// recording as <c>&lt;|audio&gt;</c> rows <c>&lt;audio|&gt;</c> (mtmd's <c>aud_beg</c> / <c>aud_end</c>) where the template wrote <c>&lt;|audio|&gt;</c>
    /// (transformers' Gemma 4 processor: one <c>&lt;|audio|&gt;</c> per row); the rows stay causal (<c>mtmd_decode_use_non_causal</c> is false for audio).
    /// </summary>
    /// <remarks>
    /// Gemma 4 E2B / E4B's <c>gemma4a</c> (llama.cpp's <c>mtmd_graph_gemma4a</c>, #1337) is the <c>gemma4-conformer</c> tower: <c>clip.audio.block_count</c>
    /// conformer blocks of <c>clip.audio.embedding_length</c> with <c>clip.audio.attention.head_count</c> heads over <c>clip.audio.num_mel_bins</c> log-mel
    /// bins; its norms use eps 1e-6 whatever <c>clip.audio.attention.layer_norm_epsilon</c> says (llama.cpp: a converter mistake). Same prompt frame.
    /// </remarks>
    private static void AudioKeys(GgufMetadataView g, string a, Dictionary<string, object> md)
    {
        if (IsGemma4Conformer(g))
        {
            md[a + "tower"] = "gemma4-conformer";
            md[a + "layer_count"] = (int)g.Int("audio.block_count");
            md[a + "hidden_size"] = (int)g.Int("audio.embedding_length");
            md[a + "head_count"] = (int)g.Int("audio.attention.head_count");
            md[a + "mel_bins"] = (int)g.Int("audio.num_mel_bins");
        }
        else if (g.Raw("audio.projector_type") is "gemma4ua" && g.Tensor("mm.a.input_projection.weight") is { } projection)
        {
            md[a + "tower"] = "waveform-frames";
            md[a + "hidden_size"] = (int)projection.Shape[1].Fixed;
        }
        else
        {
            return;
        }

        md[a + "norm_eps"] = 1e-6f;
        md[a + "sample_rate"] = 16000;
        md[a + "chat.begin_token"] = "<|audio>";
        md[a + "chat.row_token"] = "<|audio|>";
        md[a + "chat.end_token"] = "<audio|>";
        md[a + "chat.marker"] = "<|audio|>";
        md[a + "chat.causal"] = true;
    }

    /// <summary>The clamp suffixes of Gemma 4's clippable linears (llama.cpp's <c>clamp_info_map</c>).</summary>
    private static readonly string[] s_clampSuffixes = [".input_min", ".input_max", ".output_min", ".output_max"];

    private static string? ClampSuffix(string name) => s_clampSuffixes.FirstOrDefault(s => name.EndsWith(s, StringComparison.Ordinal));

    private static float[] ToFloats(Array a) => a.Cast<object>().Select(Convert.ToSingle).ToArray();

    // The processor's pixel bounds, as clip.vision.min_pixels or (current converters) clip.vision.image_min_pixels.
    private static long? Pixels(GgufMetadataView g, string key)
        => g.Has("vision." + key) ? g.Int("vision." + key) : g.Has("vision.image_" + key) ? g.Int("vision.image_" + key) : null;

    [GeneratedRegex(@"^v\.blk\.(\d+)\.(.+)$")]
    private static partial Regex Block();

    [GeneratedRegex(@"^v\.deepstack\.(\d+)\.(norm|fc1|fc2)\.(weight|bias)$")]
    private static partial Regex Deepstack();

    /// <summary>Per-block tensors, GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["ln1.weight"] = "input_norm.weight",
        ["ln1.bias"] = "input_norm.bias",
        ["ln2.weight"] = "post_attention_norm.weight",
        ["ln2.bias"] = "post_attention_norm.bias",
        ["attn_post_norm.weight"] = "attention.post_norm.weight",
        ["ffn_post_norm.weight"] = "mlp.post_norm.weight",
        ["attn_q_norm.weight"] = "attention.q_norm.weight",
        ["attn_k_norm.weight"] = "attention.k_norm.weight",
        ["attn_qkv.weight"] = "attention.qkv.weight",
        ["attn_qkv.bias"] = "attention.qkv.bias",
        ["attn_q.weight"] = "attention.q.weight",
        ["attn_q.bias"] = "attention.q.bias",
        ["attn_k.weight"] = "attention.k.weight",
        ["attn_k.bias"] = "attention.k.bias",
        ["attn_v.weight"] = "attention.v.weight",
        ["attn_v.bias"] = "attention.v.bias",
        ["ffn_gate.weight"] = "mlp.gate.weight",
        ["ffn_gate.bias"] = "mlp.gate.bias",
        ["attn_out.weight"] = "attention.o.weight",
        ["attn_out.bias"] = "attention.o.bias",
        ["ffn_up.weight"] = "mlp.up.weight",
        ["ffn_up.bias"] = "mlp.up.bias",
        ["ffn_down.weight"] = "mlp.down.weight",
        ["ffn_down.bias"] = "mlp.down.bias",
        ["conv2d_in_proj.weight"] = "conv.in_proj.weight",
        ["conv2d_spatial.weight"] = "conv.spatial.weight",
        ["conv2d_out_proj.weight"] = "conv.out_proj.weight",
        ["ls1.weight"] = "attention.layer_scale",
        ["ls2.weight"] = "mlp.layer_scale",
    };

    /// <summary>Tower tensors outside the blocks, GGUF name to canonical name.</summary>
    private static readonly Dictionary<string, string> s_global = new(StringComparer.Ordinal)
    {
        // One patch-embedding tensor per temporal frame, merged by Transform.
        ["v.patch_embd.weight"] = "vision.patch_embed.weight.0",
        ["v.patch_embd.weight.1"] = "vision.patch_embed.weight.1",
        ["v.patch_embd.bias"] = "vision.patch_embed.bias",
        ["v.position_embd.weight"] = "vision.position_embedding.weight",
        ["v.post_ln.weight"] = "vision.merger.norm.weight",
        ["v.post_ln.bias"] = "vision.merger.norm.bias",
        ["mm.0.weight"] = "vision.merger.up.weight",
        ["mm.0.bias"] = "vision.merger.up.bias",
        ["mm.2.weight"] = "vision.merger.down.weight",
        ["mm.2.bias"] = "vision.merger.down.bias",
    };

    /// <inheritdoc/>
    /// <remarks>
    /// The audio half of a vision mmproj whose audio projector is not read (<see cref="AudioKeys"/> reads <c>gemma4ua</c> and <c>gemma4a</c>): its
    /// <c>a.*</c> and <c>mm.a.*</c> tensors are left out, so the file serves images (#1335).
    /// </remarks>
    public bool IgnoresTensor(string ggufName, GgufMetadataView gguf)
        => (ggufName.StartsWith("a.", StringComparison.Ordinal) || ggufName.StartsWith("mm.a.", StringComparison.Ordinal))
            && gguf.Raw("audio.projector_type") is string audio && audio is not ("gemma4ua" or "gemma4a")
            && (gguf.Raw("projector_type") ?? gguf.Raw("vision.projector_type")) is string;

    /// <summary>Whether the file's audio half is Gemma 4 E2B / E4B's conformer (<c>gemma4a</c>) next to a vision tower.</summary>
    private static bool IsGemma4Conformer(GgufMetadataView g)
        => g.Raw("audio.projector_type") is "gemma4a" && (g.Raw("projector_type") ?? g.Raw("vision.projector_type")) is string;

    /// <summary>
    /// The canonical name of a <c>gemma4a</c> conformer tensor (<see cref="Architectures.Gemma4AudioTowerGraph"/>'s <c>audio.*</c> names), or null. llama.cpp's
    /// converter swaps the convolution module's two norms: <c>conv_norm</c> is the module's input norm, <c>norm_conv</c> the norm after the depthwise
    /// convolution (mtmd_model_loader reads them in reverse). Biases llama.cpp's graph ignores (FFN, q / k / v, pointwise) are not mapped.
    /// </summary>
    private static string? MapGemma4AudioName(string name)
    {
        if (s_gemma4Audio.TryGetValue(name, out var global))
        {
            return global;
        }

        if (Gemma4AudioConv().Match(name) is { Success: true } conv)
        {
            return $"audio.conv.{conv.Groups[1].Value}.{conv.Groups[2].Value}";
        }

        return Gemma4AudioBlock().Match(name) is { Success: true } m && s_gemma4AudioLayer.TryGetValue(m.Groups[2].Value, out var c)
            ? $"audio.layers.{m.Groups[1].Value}.{c}"
            : null;
    }

    [GeneratedRegex(@"^a\.conv1d\.(\d+)\.(weight|bias|norm\.weight)$")]
    private static partial Regex Gemma4AudioConv();

    [GeneratedRegex(@"^a\.blk\.(\d+)\.(.+)$")]
    private static partial Regex Gemma4AudioBlock();

    /// <summary>The <c>gemma4a</c> tensors outside the blocks, GGUF name to canonical name.</summary>
    private static readonly Dictionary<string, string> s_gemma4Audio = new(StringComparer.Ordinal)
    {
        ["a.input_projection.weight"] = "audio.conv_out.weight",
        ["a.input_projection.bias"] = "audio.conv_out.bias",
        ["a.pre_encode.out.weight"] = "audio.output_proj.weight",
        ["a.pre_encode.out.bias"] = "audio.output_proj.bias",
        ["mm.a.soft_emb_norm.weight"] = "audio.projector_norm.weight",
        ["mm.a.input_projection.weight"] = "audio.projector.weight",
    };

    /// <summary>The <c>gemma4a</c> block tensors, GGUF suffix to canonical suffix.</summary>
    private static readonly Dictionary<string, string> s_gemma4AudioLayer = new(StringComparer.Ordinal)
    {
        ["ffn_norm.weight"] = "mlp.norm.weight",
        ["ffn_up.weight"] = "mlp.up.weight",
        ["ffn_down.weight"] = "mlp.down.weight",
        ["ffn_post_norm.weight"] = "mlp.post_norm.weight",
        ["attn_pre_norm.weight"] = "attention.norm.weight",
        ["ln1.weight"] = "attention.norm.weight",
        ["attn_q.weight"] = "attention.q.weight",
        ["attn_k.weight"] = "attention.k.weight",
        ["attn_v.weight"] = "attention.v.weight",
        ["attn_out.weight"] = "attention.o.weight",
        ["attn_out.bias"] = "attention.o.bias",
        ["per_dim_scale.weight"] = "attention.q_scale",
        ["per_dim_k_scale.weight"] = "attention.k_scale",
        ["attn_k_rel.weight"] = "attention.relative_k.weight",
        ["attn_post_norm.weight"] = "attention.post_norm.weight",
        ["conv_norm.weight"] = "conv.norm.weight",
        ["conv_pw1.weight"] = "conv.pointwise1.weight",
        ["conv_dw.weight"] = "conv.depthwise.weight",
        ["conv_dw.bias"] = "conv.depthwise.bias",
        ["norm_conv.weight"] = "conv.depthwise_norm.weight",
        ["conv_pw2.weight"] = "conv.pointwise2.weight",
        ["ffn_norm_1.weight"] = "mlp2.norm.weight",
        ["ffn_up_1.weight"] = "mlp2.up.weight",
        ["ffn_down_1.weight"] = "mlp2.down.weight",
        ["ffn_post_norm_1.weight"] = "mlp2.post_norm.weight",
        ["ln2.weight"] = "output_norm.weight",
    };

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (IsDeepseekOcr(g))
        {
            return MapDeepseekOcrName(name);
        }

        if (ClampSuffix(name) is { } clamp)
        {
            // Gemma 4's clippable linears (E2B / E4B vision tower): the input / output bounds of a linear sit next to its weight,
            // e.g. v.blk.0.attn_q.input_min → vision.layers.0.attention.q.input_min (VisionTowerGraph clamps around the product).
            return MapWeightName(name[..^clamp.Length] + ".weight", g) is { } weight && weight.EndsWith(".weight", StringComparison.Ordinal)
                ? weight[..^".weight".Length] + clamp
                : null;
        }

        if ((name.StartsWith("a.", StringComparison.Ordinal) || name.StartsWith("mm.a.", StringComparison.Ordinal)) && IsGemma4Conformer(g))
        {
            return MapGemma4AudioName(name);
        }

        if (Find(g).Names is { } names && names.TryGetValue(name, out var projectorName))
        {
            return projectorName;
        }

        if (Find(g).Llama4Tiles && Block().Match(name) is { Success: true } llama4 && llama4.Groups[2].Value.StartsWith("attn_post_norm.", StringComparison.Ordinal))
        {
            // llama.cpp HEAD's converter names Llama 4's post_attention_layernorm attn_post_norm; older files call it ln2.
            return $"vision.layers.{llama4.Groups[1].Value}.post_attention_norm.{llama4.Groups[2].Value["attn_post_norm.".Length..]}";
        }

        if (s_global.TryGetValue(name, out var globalName))
        {
            return globalName;
        }

        var ds = Deepstack().Match(name);
        if (ds.Success)
        {
            string module = ds.Groups[2].Value switch { "fc1" => "up", "fc2" => "down", _ => "norm" };
            return $"vision.deepstack.{ds.Groups[1].Value}.{module}.{ds.Groups[3].Value}";
        }

        var m = Block().Match(name);
        return m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var c) ? $"vision.layers.{m.Groups[1].Value}.{c}" : null;
    }

    /// <summary>
    /// The patch-embedding convolution is stored as one 2-D kernel per temporal frame ([hidden, C, p, p] each);
    /// the canonical weight is the 3-D kernel flattened as [hidden, C·frames·p·p] in (channel, frame, row, col) order.
    /// </summary>
    /// <inheritdoc/>
    public void Transform(Dictionary<string, WeightInfo> weights, GgufMetadataView g)
    {
        if (IsDeepseekOcr(g))
        {
            TransformDeepseekOcr(weights);
            return;
        }

        weights.Remove(UnusedWeight);
        foreach (var name in weights.Keys.Where(k => k.StartsWith("audio.layers.", StringComparison.Ordinal) && k.EndsWith(".conv.depthwise.weight", StringComparison.Ordinal)).ToArray())
        {
            // Gemma 4's depthwise kernel [C, K] (ggml_ssm_conv's) as Conv1d's [C, 1, K].
            var depthwise = weights[name];
            if (depthwise.Shape.Rank == 2)
            {
                weights[name] = depthwise.As(name, new Shape(depthwise.Shape[0].Fixed, 1, depthwise.Shape[1].Fixed));
            }
        }

        if (weights.TryGetValue("vision.position_embedding.weight", out var tables) && tables.Shape.Rank == 3)
        {
            // Gemma 4's two tables [2, rows, hidden] (x then y) as one [2·rows, hidden] table; Kimi K2.5's grid [H, W, hidden] in raster order.
            weights["vision.position_embedding.weight"] = tables.As("vision.position_embedding.weight", new Shape(tables.Shape[0].Fixed * tables.Shape[1].Fixed, tables.Shape[2].Fixed));
        }

        SplitClassPosition(weights, classRowLast: Find(g).Llama4Tiles);
        if (!Find(g).Llama4Tiles && weights.TryGetValue("vision.merger.out.weight", out var projection) && projection.Shape.Rank == 2
            && projection.Shape[1].Fixed == g.Int("vision.projection_dim") && projection.Shape[0].Fixed != projection.Shape[1].Fixed)
        {
            // Gemma 3's mm.input_projection is a [vision, text] matrix (x · W), the transpose of a linear weight.
            long r = projection.Shape[0].Fixed;
            long c = projection.Shape[1].Fixed;
            weights["vision.merger.out.weight"] = projection.As(projection.Name, new Shape(1, r * c)).TransposeRowBlocks("vision.merger.out.weight", r, c)
                .As("vision.merger.out.weight", new Shape(c, r));
        }

        SwapLegacyMlpNames(weights, g);
        foreach (var name in weights.Keys.Where(k => k.EndsWith(".conv.spatial.weight", StringComparison.Ordinal)).ToArray())
        {
            // LFM3-VL's depthwise kernel [hidden, 1, k, k] as one row of taps per kernel position, [k², hidden].
            var spatial = weights[name];
            long depth = spatial.Shape[0].Fixed;
            long taps = spatial.Shape.Elements() / depth;
            weights[name] = spatial.As(name, new Shape(1, depth * taps)).TransposeRowBlocks(name, depth, taps).As(name, new Shape(taps, depth));
        }

        if (weights.Remove("vision.merger.downsample.weight", out var kernel) && kernel.Shape.Rank == 4)
        {
            // GLM-4V's m×m convolution kernel [out, C, m, m] as the linear map of a merged row laid out (row, column, channel).
            weights["vision.merger.downsample.weight"] = kernel.TransposeRowBlocks("vision.merger.downsample.weight", kernel.Shape[1].Fixed,
                kernel.Shape[2].Fixed * kernel.Shape[3].Fixed);
        }
        else if (kernel is not null && Find(g).ProjectorWidth)
        {
            // Pixtral's merger reads torch's unfold of the m×m window, (channel, row, column) per merged row; the tower's merged row is
            // (row, column, channel). Float weights are transposed per row, quantized ones read their input in the unfold order.
            weights["vision.merger.downsample.weight"] = UnfoldOrder(kernel, g.Int("vision.embedding_length"), kernel.Shape[1].Fixed / g.Int("vision.embedding_length"));
        }
        else if (kernel is not null)
        {
            weights["vision.merger.downsample.weight"] = kernel;
        }

        if (weights.TryGetValue("vision.merger.row_separator", out var separator) && separator.Shape.Rank != 1)
        {
            weights["vision.merger.row_separator"] = separator.As(separator.Name, new Shape(separator.Shape.Elements()));
        }

        // HunyuanVL's projector convolutions: the m×m kernel mm.0 [out, C, m, m] as the linear map of a merged row laid out (row, column,
        // channel), the 1×1 kernel mm.2 [out, in, 1, 1] as a plain linear map.
        if (weights.TryGetValue("vision.merger.up.weight", out var up) && up.Shape.Rank == 4)
        {
            weights["vision.merger.up.weight"] = up.TransposeRowBlocks("vision.merger.up.weight", up.Shape[1].Fixed, up.Shape[2].Fixed * up.Shape[3].Fixed);
        }

        if (weights.TryGetValue("vision.merger.down.weight", out var down) && down.Shape.Rank == 4)
        {
            weights["vision.merger.down.weight"] = down.As("vision.merger.down.weight", new Shape(down.Shape[0].Fixed, down.Shape.Elements() / down.Shape[0].Fixed));
        }

        int frames = Find(g).TemporalPatchSize;
        var parts = new WeightInfo[frames];
        for (int t = 0; t < frames; t++)
        {
            string frameName = $"vision.patch_embed.weight.{t}";
            parts[t] = weights.Remove(frameName, out var w) ? w : throw new InvalidDataException($"clip GGUF: tensor for temporal frame {t} of the patch embedding is missing.");
        }
        long hidden = parts[0].Shape[0].Fixed;
        long perFrame = parts[0].Shape.Elements() / hidden;
        foreach (var w in parts)
        {
            if (w.Type != parts[0].Type || w.Shape.Elements() != parts[0].Shape.Elements())
            {
                throw new InvalidDataException("clip GGUF: patch embedding frames differ in type or size.");
            }
        }

        int patchSide = g.Int("vision.patch_size") * Find(g).PatchScale;
        int channels = (int)(perFrame / (patchSide * patchSide));
        long plane = perFrame / channels;   // p·p elements per channel and frame
        var shape = new Shape(hidden, channels * frames * plane);
        var type = parts[0].Type;
        weights["vision.patch_embed.weight"] = WeightInfo.Derived("vision.patch_embed.weight", type, shape, () =>
        {
            int eb = type.ElementSize;
            var src = new List<PooledBuffer<byte>>(parts.Length);
            try
            {
                foreach (var p in parts)
                {
                    src.Add(p.ReadPooled());
                }

                var dst = new byte[hidden * channels * frames * plane * eb];
                long o = 0;
                for (long h = 0; h < hidden; h++)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        for (int t = 0; t < frames; t++, o += plane * eb)
                        {
                            src[t].Span.Slice((int)((h * channels + c) * plane * eb), (int)(plane * eb)).CopyTo(dst.AsSpan((int)o, (int)(plane * eb)));
                        }
                    }
                }

                return dst;
            }
            finally
            {
                foreach (var buffer in src)
                {
                    buffer.Dispose();
                }
            }
        });
    }

    /// <summary>
    /// A linear map of torch-unfolded windows ([out, hidden·k], input (channel, window position)) as a map of rows laid out (window position,
    /// channel): the float weight's rows transposed as [hidden, k] blocks, a quantized one with the matching <see cref="WeightInfo.InputOrder"/>.
    /// </summary>
    private static WeightInfo UnfoldOrder(WeightInfo w, long hidden, long k)
    {
        if (!w.Type.IsQuantized)
        {
            return w.TransposeRowBlocks(w.Name, hidden, k);
        }

        var order = new int[hidden * k];
        for (long c = 0; c < hidden; c++)
        {
            for (long j = 0; j < k; j++)
            {
                order[c * k + j] = (int)(j * hidden + c);
            }
        }

        if (w.InputOrder is not null)
        {
            throw new NotSupportedException($"{w.Name}: an input order is already set.");
        }

        return new WeightInfo { Name = w.Name, Type = w.Type, Shape = w.Shape, Source = w.Source, InputOrder = order, ScaleRowBlock = w.ScaleRowBlock, Activations = w.Activations };
    }

    /// <summary>
    /// EVA2-CLIP towers (a <c>vision.class_embedding</c>): row 0 of the position embedding (the last row with <paramref name="classRowLast"/>, Llama 4)
    /// is the class token's (<c>vision.class_position_embedding</c>), the rest the patch grid; the class embedding and the begin / end rows are vectors.
    /// Files with a tensor of its own for the class row's position (Inkling 2) keep the grid as it is.
    /// </summary>
    private static void SplitClassPosition(Dictionary<string, WeightInfo> weights, bool classRowLast = false)
    {
        if (!weights.TryGetValue("vision.class_embedding", out var cls))
        {
            return;
        }

        static WeightInfo Vector(WeightInfo w) => w.As(w.Name, new Shape(w.Shape.Elements()));
        weights[cls.Name] = Vector(cls);
        if (weights.TryGetValue("vision.class_position_embedding", out var own))
        {
            weights[own.Name] = Vector(own);
            return;
        }

        foreach (string row in new[] { "vision.merger.begin", "vision.merger.end" })
        {
            if (weights.TryGetValue(row, out var w))
            {
                weights[row] = Vector(w);
            }
        }

        var positions = weights["vision.position_embedding.weight"];
        long count = positions.Shape[0].Fixed;
        weights["vision.class_position_embedding"] = Vector(positions.RowSlice("vision.class_position_embedding", classRowLast ? count - 1 : 0, 1));
        weights["vision.position_embedding.weight"] = positions.RowSlice("vision.position_embedding.weight", classRowLast ? 0 : 1, count - 1);
    }

    /// <summary>
    /// Files written by the old Qwen2-VL conversion scripts call the MLP's first projection <c>ffn_down</c> and its second <c>ffn_up</c>. As in
    /// llama.cpp, a "down" projection that reads hidden-size inputs is recognised as such and the two (with their biases) trade names.
    /// </summary>
    private static void SwapLegacyMlpNames(Dictionary<string, WeightInfo> weights, GgufMetadataView g)
    {
        long hidden = g.Int("vision.embedding_length");
        for (int il = 0; weights.ContainsKey($"vision.layers.{il}.mlp.down.weight"); il++)
        {
            string up = $"vision.layers.{il}.mlp.up.";
            string down = $"vision.layers.{il}.mlp.down.";
            if (!weights.TryGetValue(up + "weight", out var upWeight) || weights[down + "weight"].Shape[1].Fixed != hidden || upWeight.Shape[1].Fixed == hidden)
            {
                continue;
            }

            foreach (string kind in new[] { "weight", "bias" })
            {
                bool hasUp = weights.Remove(up + kind, out var u);
                bool hasDown = weights.Remove(down + kind, out var d);
                if (hasDown)
                {
                    weights[up + kind] = d!.As(up + kind, d.Shape);
                }

                if (hasUp)
                {
                    weights[down + kind] = u!.As(down + kind, u.Shape);
                }
            }
        }
    }
}
