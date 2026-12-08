namespace Sharplight.VideoGeneration;

/// <summary>
/// The graph contract between video-generation adapters and the built-in video diffusion pipeline (<see cref="VideoDiffusionGenerator"/>):
/// graph names, input and output names and the dimension names a model is rebuilt with for other sizes. Latent videos are
/// [C, T, h, w] (channels, latent frames, latent rows, latent columns), the layout of the reference implementations, so explicit
/// initial noise maps 1:1.
/// </summary>
/// <remarks>
/// Graphs and their values:
/// <list type="bullet">
/// <item><see cref="TextEncode"/> (component <c>text-encoder</c>): inputs <see cref="Tokens"/> i32 [L] (one prompt padded to the
/// context length) and optionally <see cref="TokenMask"/> f32 [L] (1 for the prompt's tokens, 0 for the padding, which no token attends to);
/// output <see cref="Hidden"/> f32 [L, D]. With the mask input the pipeline zeroes the padding rows (the conditioning of the Wan pipelines);
/// without it the rows are kept and the denoiser takes <see cref="ContextMask"/> (LTX-Video).</item>
/// <item><see cref="Denoise"/> (component <c>transformer</c>): inputs <see cref="Latent"/> f32 [C, T, h, w], <see cref="Timestep"/> f32
/// [1] (σ · 1000), or [tokens] when the denoiser takes per-token timesteps (<see cref="VideoConfigKeys.TokenTimesteps"/>: the tokens of
/// a conditioning first frame get 0), and <see cref="Context"/> f32 [L, D]; output <see cref="Prediction"/> f32 [C, T, h, w] (the
/// flow velocity). One video per run; classifier-free guidance runs the conditional and unconditional contexts one after the other.</item>
/// <item><see cref="VaeDecodeFirst"/> and <see cref="VaeDecodeNext"/> (component <c>vae</c>): the causal VAE decoder, streamed over the
/// latent frames. The first graph decodes latent frame 0 ([C, h, w] in model space; the graph undoes the latent normalization) into
/// one frame, the next graph one further latent frame into <see cref="VideoConfigKeys.TemporalDownscale"/> frames; output
/// <see cref="Frames"/> f32 [n, 3, H, W] in [0, 1]. The causal convolutions carry their last two input frames from chunk to chunk:
/// the next graph takes them as inputs <c>cache_in.{name}</c> [2, Cᵢ, Hᵢ, Wᵢ] and both graphs return the new ones as outputs
/// <c>cache_out.{name}</c> (the last one or two input frames); the pipeline keeps, per name, the last two frames it has seen
/// (zeros before the first), so a cache the first graph does not return stays zero.</item>
/// <item><see cref="VaeDecode"/> (component <c>vae</c>, instead of the streamed pair): the whole latent video [C, T, h, w] in model space to
/// <see cref="Frames"/> f32 [F, 3, H, W] in [0, 1] (non-causal decoders).</item>
/// <item><see cref="VaeEncode"/> (component <c>vae</c>, optional): the causal VAE encoder of one image, input <see cref="Image"/> f32
/// [3, H, W] in [0, 1]; output <see cref="Latent"/> f32 [C, h, w] (the normalized mean of the first latent frame), for image-to-video.</item>
/// <item><see cref="ImageEncode"/> (component <c>vision-encoder</c>, optional): an image encoder whose states condition the denoiser
/// (Wan 2.1 I2V / FLF2V: CLIP ViT-H/14's penultimate hidden states), input <see cref="Image"/> f32 [P, 3·p²] (the image prepared by the
/// component's image processor and cut into p×p patches), output <see cref="ImageHidden"/> f32 [N, E]; the denoiser then takes
/// <see cref="ImageContext"/> f32 [N · images, E], the states of the start image (and of the last image) one after the other.</item>
/// <item>A denoiser over one packed audio-video sequence (MiniMax H3, <c>MiniMaxH3TransformerGraphBuilder</c>) takes, beside
/// <see cref="Latent"/> and <see cref="Context"/>: <see cref="AudioLatent"/> f32 [audio rows, A], <see cref="Timestep"/> f32 [4] (σ · 1000
/// of the generated video, the generated audio, the conditioning video and the conditioning audio rows), <see cref="Positions"/> f32
/// [rows, 3] (every row's rotary (t, h, w) position, in the graph's row order) and, when the layout has conditioning rows,
/// <see cref="ConditionRows"/> f32 [rows, C · patch] and <see cref="AudioConditionRows"/> f32 [rows, A]; it returns
/// <see cref="Prediction"/> and <see cref="AudioPrediction"/> f32 [audio rows, A]. Its row counts are the dimensions
/// <see cref="ContextLengthDimension"/>, <see cref="VisionRowsDimension"/>, <see cref="ConditionRowsDimension"/>,
/// <see cref="AudioRowsDimension"/> and <see cref="AudioConditionRowsDimension"/>.</item>
/// <item>The MiniMax H3 video VAE (<c>MiniMaxH3VideoVaeGraphBuilder</c>; the host side is <c>MiniMaxH3VideoVae</c>) works per spatial tile
/// and temporal chunk: <see cref="VaeEncodeFrame"/> (input <see cref="Image"/> f32 [3, H, W] in [0, 1]) and <see cref="VaeEncodeClip"/>
/// (input <see cref="Frames"/> f32 [3, F, H, W] in [0, 1], F the clip length) return <see cref="Moments"/> f32 [2C, T, h, w] (posterior
/// mean, then log-variance, before the latent normalization); <see cref="VaeDecodeClip"/> takes <see cref="Latent"/> f32 [C, T, h, w] in
/// model space and returns <see cref="Frames"/> f32 [F, 3, H, W] with 0..1 the visible range, not clamped (overlaps are blended first).
/// The graphs are built for one tile: the model's <see cref="Height"/> / <see cref="Width"/> up to the VAE's tile size.</item>
/// </list>
/// Sizes are fixed per graph; a model is rebuilt for other sizes with the <see cref="Frames"/> (latent frames), <see cref="Height"/> and
/// <see cref="Width"/> (pixels) dimensions (<c>TaskModel.DefinitionFor</c>).
/// </remarks>
internal static class VideoDiffusionGraphs
{
    /// <summary>The text encoder graph.</summary>
    public const string TextEncode = "text_encode";

    /// <summary>The denoiser graph (one evaluation of the video transformer).</summary>
    public const string Denoise = "denoise";

    /// <summary>
    /// The second denoiser graph of a two-expert model (component <see cref="SecondTransformerRole"/>; Wan 2.2 A14B's low-noise expert): the
    /// same values as <see cref="Denoise"/>, evaluated for the timesteps below the model's <see cref="VideoConfigKeys.BoundaryRatio"/>.
    /// </summary>
    public const string Denoise2 = "denoise_2";

    /// <summary>The role of the second denoiser component of a two-expert model.</summary>
    public const string SecondTransformerRole = "transformer-2";

    /// <summary>The VAE decoder graph of the first latent frame.</summary>
    public const string VaeDecodeFirst = "vae_decode_first";

    /// <summary>The VAE decoder graph of each further latent frame.</summary>
    public const string VaeDecodeNext = "vae_decode_next";

    /// <summary>The VAE decoder graph of the whole latent video (non-causal decoders, LTX-Video), used instead of the streamed pair.</summary>
    public const string VaeDecode = "vae_decode";

    /// <summary>The VAE encoder graph of one image (the first latent frame); it also returns the causal caches for <see cref="VaeEncodeNext"/>.</summary>
    public const string VaeEncode = "vae_encode";

    /// <summary>
    /// The VAE encoder graph of each further chunk of frames: input <see cref="Frames"/> f32 [3, r, H, W] in [0, 1] (r the temporal
    /// compression) with the cache inputs of the previous chunk; output <see cref="Latent"/> [C, h, w], the next latent frame (image-to-video
    /// models that condition on an encoded video of the start image followed by blank frames, Wan 2.2 I2V-A14B).
    /// </summary>
    public const string VaeEncodeNext = "vae_encode_next";

    /// <summary>Input of <see cref="TextEncode"/>: token ids.</summary>
    public const string Tokens = "tokens";

    /// <summary>Input of <see cref="TextEncode"/>: 1 for prompt tokens, 0 for padding.</summary>
    public const string TokenMask = "token_mask";

    /// <summary>Output of <see cref="TextEncode"/>: per-token conditioning.</summary>
    public const string Hidden = "hidden";

    /// <summary>Latents: input of <see cref="Denoise"/> and the decoders, output of <see cref="VaeEncode"/>.</summary>
    public const string Latent = "latent";

    /// <summary>Input of <see cref="Denoise"/>: the model timestep (per video or per token).</summary>
    public const string Timestep = "timestep";

    /// <summary>Input of <see cref="Denoise"/>: the text conditioning.</summary>
    public const string Context = "context";

    /// <summary>
    /// Optional input of <see cref="Denoise"/>: f32 [L], 1 for the prompt's tokens and 0 for the padding, which the cross-attention then
    /// ignores (LTX-Video; its text encoder runs without a mask and the padding rows are kept).
    /// </summary>
    public const string ContextMask = "context_mask";

    /// <summary>Output of <see cref="Denoise"/>.</summary>
    public const string Prediction = "prediction";

    /// <summary>Output of the decoders: frames [n, 3, H, W] in [0, 1].</summary>
    public const string Frames = "frames";

    /// <summary>The encoder graph of one frame (MiniMax H3's keyframes and reference pictures): <see cref="Image"/> → <see cref="Moments"/>.</summary>
    public const string VaeEncodeFrame = "vae_encode_frame";

    /// <summary>The encoder graph of one clip of frames (MiniMax H3's reference videos): <see cref="Frames"/> → <see cref="Moments"/>.</summary>
    public const string VaeEncodeClip = "vae_encode_clip";

    /// <summary>The decoder graph of one chunk of latent frames (MiniMax H3): <see cref="Latent"/> → <see cref="Frames"/>.</summary>
    public const string VaeDecodeClip = "vae_decode_clip";

    /// <summary>Output of <see cref="VaeEncodeFrame"/> / <see cref="VaeEncodeClip"/>: the posterior's mean and log-variance [2C, T, h, w].</summary>
    public const string Moments = "moments";

    /// <summary>Input of <see cref="VaeEncode"/>: one image [3, H, W] in [0, 1].</summary>
    public const string Image = "image";

    /// <summary>The image encoder graph (component <see cref="Models.ModelComponentRoles.VisionEncoder"/>).</summary>
    public const string ImageEncode = "image_encode";

    /// <summary>Output of <see cref="ImageEncode"/>: the image states [N, E].</summary>
    public const string ImageHidden = "image_hidden";

    /// <summary>Optional input of <see cref="Denoise"/>: the image conditioning [N · images, E].</summary>
    public const string ImageContext = "image_context";

    /// <summary>Input of a joint audio-video <see cref="Denoise"/>: the generated audio latents, one row per latent and stereo channel (channel-major).</summary>
    public const string AudioLatent = "audio_latent";

    /// <summary>Output of a joint audio-video <see cref="Denoise"/>: the prediction for <see cref="AudioLatent"/>.</summary>
    public const string AudioPrediction = "audio_prediction";

    /// <summary>Optional input of a packed-sequence <see cref="Denoise"/>: the patch rows of the conditioning video latents (keyframes, reference pictures and videos).</summary>
    public const string ConditionRows = "condition_rows";

    /// <summary>Optional input of a packed-sequence <see cref="Denoise"/>: the rows of the conditioning audio latents.</summary>
    public const string AudioConditionRows = "audio_condition_rows";

    /// <summary>Input of a packed-sequence <see cref="Denoise"/>: the rotary (t, h, w) position of every row.</summary>
    public const string Positions = "positions";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): rows of the text conditioning of a packed-sequence denoiser.</summary>
    public const string ContextLengthDimension = "contextLength";

    /// <summary>Dimension name: the last rows of the text conditioning that carry the video modality (the vision rows of presented pictures).</summary>
    public const string VisionRowsDimension = "visionRows";

    /// <summary>Dimension name: conditioning video rows of a packed-sequence denoiser.</summary>
    public const string ConditionRowsDimension = "conditionRows";

    /// <summary>Dimension name: generated audio rows of a joint audio-video denoiser.</summary>
    public const string AudioRowsDimension = "audioRows";

    /// <summary>Dimension name: conditioning audio rows of a packed-sequence denoiser.</summary>
    public const string AudioConditionRowsDimension = "audioConditionRows";

    /// <summary>Name prefix of the decoders' cache inputs.</summary>
    public const string CacheInPrefix = "cache_in.";

    /// <summary>Name prefix of the decoders' cache outputs.</summary>
    public const string CacheOutPrefix = "cache_out.";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): latent frames of the denoiser.</summary>
    public const string FramesDimension = "frames";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): video height in pixels.</summary>
    public const string Height = "height";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): video width in pixels.</summary>
    public const string Width = "width";

    /// <summary>
    /// Adapter dimension: 1 when the model is rebuilt for one spatial decode tile (<see cref="Height"/> / <see cref="Width"/> are the
    /// tile's pixels, multiples of the VAE's downscale only); adapters then need to build only the VAE decoder graphs at that size, and their
    /// frames unclamped (the pipeline blends the tiles and clamps after, as diffusers does).
    /// </summary>
    public const string DecodeTileDimension = "decodeTile";
}
