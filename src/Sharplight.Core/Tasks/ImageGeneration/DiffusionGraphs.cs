namespace Sharplight.ImageGeneration;

/// <summary>
/// The graph contract between image-generation adapters and the built-in latent-diffusion pipeline: graph names, input and output
/// names, the batch symbol and the dimension names a model is rebuilt with for other image sizes. An adapter whose model follows it
/// (any UNet or DiT denoiser with a VAE and one or two text encoders) is served by the pipeline without code of its own.
/// </summary>
/// <remarks>
/// Graphs and their values:
/// <list type="bullet">
/// <item><see cref="TextEncode"/> (component <c>text-encoder</c>): input <see cref="Tokens"/> i32 [L] (one padded prompt); outputs
/// <see cref="Hidden"/> f32 [L, D] (the per-token conditioning) and / or <see cref="Pooled"/> f32 [P].</item>
/// <item><see cref="TextEncode2"/> (optional; component <c>text-encoder</c> (SDXL's second CLIP encoder) or <c>text-encoder-2</c>
/// (FLUX's T5)): the same values. A <c>tokenizer-2</c> component, when present, tokenizes its prompts to its own
/// <see cref="DiffusionConfigKeys.ContextLength"/>; otherwise the first tokenizer's tokens are reused with the padding id
/// <see cref="DiffusionConfigKeys.SecondPadId"/> after the end token.</item>
/// <item><see cref="TextEncode3"/> (optional; component <see cref="ThirdTextEncoderRole"/> with its own <see cref="ThirdTokenizerRole"/>,
/// SD3's T5): the same values.</item>
/// <item>Conditioning: the <see cref="Hidden"/> outputs of the text graphs are joined per token ([L, D1 + D2]; graphs without one, such
/// as FLUX's CLIP encoder, only contribute their pooled embedding); a component whose config sets
/// <see cref="DiffusionConfigKeys.JoinSequence"/> (SD3's T5) appends its rows along the sequence instead, the narrower rows padded with
/// zeros to the wider width ([L1 + L3, max(D1 + D2, D3)]). The pooled embedding is the concatenation of every pooled output in encoder
/// order (SDXL: only the second encoder has one; FLUX: only the first; SD3: both CLIP encoders).</item>
/// <item><see cref="Denoise"/> (component <c>denoiser</c>): inputs <see cref="Latent"/> f32 [N, C, h, w] (the sampler's scaled model
/// input), <see cref="Timestep"/> f32 [N] (the sampler's model timestep; σ · 1000 for flow models) and <see cref="Context"/> f32
/// [N, L, D]; output <see cref="Prediction"/> f32 [N, C, h, w] (what the scheduler's prediction type says: noise, velocity, sample or
/// flow velocity). N is the symbolic <see cref="BatchSymbol"/> or a fixed batch (a denoiser built for one row is run once per row of
/// a guided step). Denoisers with added conditioning (SDXL) also take <see cref="Pooled"/> f32 [N, P] and
/// <see cref="SizeConditions"/> f32 [N, 6] (original height and width, crop top and left, target height and width, in pixels);
/// pooled-modulated transformers (FLUX) take <see cref="Pooled"/> alone, guidance-distilled ones (FLUX.1-dev) <see cref="Guidance"/>
/// f32 [N], the guidance scale, which then replaces classifier-free guidance.</item>
/// <item><see cref="VaeDecode"/> (component <c>vae</c>): input <see cref="Latent"/> f32 [N, C, h, w] in model space (the graph undoes
/// the latent scaling); output <see cref="Image"/> f32 [N, 3, H, W] in [0, 1].</item>
/// <item><see cref="VaeEncode"/> (component <c>vae</c>): input <see cref="Image"/> f32 [N, 3, H, W] in [0, 1]; output <see cref="Latent"/>
/// f32 [N, C, h, w] in model space (the scaled mean of the latent distribution).</item>
/// </list>
/// Spatial sizes are fixed per graph; a model built for its native size is rebuilt for others with the <see cref="Height"/> and
/// <see cref="Width"/> dimensions (<c>TaskModel.DefinitionFor</c>).
/// </remarks>
internal static class DiffusionGraphs
{
    /// <summary>The text encoder graph.</summary>
    public const string TextEncode = "text_encode";

    /// <summary>The optional second text encoder graph (SDXL).</summary>
    public const string TextEncode2 = "text_encode_2";

    /// <summary>The optional third text encoder graph (SD3's T5 encoder, component <see cref="ThirdTextEncoderRole"/>).</summary>
    public const string TextEncode3 = "text_encode_3";

    /// <summary>The denoiser graph (one evaluation of the UNet / DiT).</summary>
    public const string Denoise = "denoise";

    /// <summary>The VAE decoder graph: model latents to images.</summary>
    public const string VaeDecode = "vae_decode";

    /// <summary>The VAE encoder graph: images to model latents.</summary>
    public const string VaeEncode = "vae_encode";

    /// <summary>
    /// The optional tiny autoencoder's decoder graph (component <see cref="TinyVaeRole"/>, TAESD): the inputs and outputs of
    /// <see cref="VaeDecode"/>, much cheaper and less faithful (previews, <see cref="ImageGenerationOptions.TinyAutoencoder"/>).
    /// </summary>
    public const string TinyVaeDecode = "tiny_vae_decode";

    /// <summary>The optional tiny autoencoder's encoder graph (component <see cref="TinyVaeRole"/>): the inputs and outputs of <see cref="VaeEncode"/>.</summary>
    public const string TinyVaeEncode = "tiny_vae_encode";

    /// <summary>The role of the optional tiny autoencoder component (graphs <see cref="TinyVaeDecode"/>, <see cref="TinyVaeEncode"/>).</summary>
    public const string TinyVaeRole = "tiny-vae";

    /// <summary>
    /// The optional ControlNet-conditioned denoiser graph (component <see cref="ControlNetRole"/>; UNet, FLUX.1 and SD3 models with a ControlNet): the
    /// inputs and output of <see cref="Denoise"/> plus <see cref="ControlScale"/> and either <see cref="ControlImage"/> (UNet and XLabs FLUX
    /// ControlNets) or <see cref="ControlLatent"/> (other FLUX ControlNets and SD3 ControlNets; the component's config then has
    /// <see cref="ControlLatentConfigKey"/> true), and <see cref="ControlMode"/> for union ControlNets. FLUX and SD3 ControlNets (config
    /// <see cref="ControlNetsConfigKey"/>) take K control
    /// conditions per run instead of one per batch row: the control inputs' first dimension is K (dimension <see cref="Controls"/>).
    /// </summary>
    public const string DenoiseControl = "denoise_control";

    /// <summary>The role of the optional ControlNet component (graph <see cref="DenoiseControl"/>).</summary>
    public const string ControlNetRole = "controlnet";

    /// <summary>
    /// Input of <see cref="DenoiseControl"/>: the control image per batch row, f32 [N, 3, H, W] in [0, 1] at the output size; a UNet
    /// multi-ControlNet set (<see cref="ControlPerRowConfigKey"/>) takes the K images of each row as [N, 3·K, H, W].
    /// </summary>
    public const string ControlImage = "control_image";

    /// <summary>
    /// Input of <see cref="DenoiseControl"/> of FLUX and SD3 ControlNets: the control image's model latents per batch row (the VAE encoder's output,
    /// as <see cref="VaeEncode"/> gives it for the control image resized to the output size), f32 [N, C, h, w].
    /// </summary>
    public const string ControlLatent = "control_latent";

    /// <summary>Config key of the ControlNet component: true when <see cref="DenoiseControl"/> takes <see cref="ControlLatent"/>.</summary>
    public const string ControlLatentConfigKey = "controlLatent";

    /// <summary>
    /// Input of <see cref="DenoiseControl"/>: the scale of the ControlNet's residuals per batch row, f32 [N] (0: no control); FLUX ControlNets:
    /// per control condition, f32 [K]; a UNet multi-ControlNet set (<see cref="ControlPerRowConfigKey"/>): per batch row and ControlNet, f32 [N, K].
    /// </summary>
    public const string ControlScale = "control_scale";

    /// <summary>Input of <see cref="DenoiseControl"/> of union FLUX ControlNets: the control mode per condition, i32 [K] (rows of the mode embedding).</summary>
    public const string ControlMode = "control_mode";

    /// <summary>
    /// Config key of the ControlNet component of FLUX ControlNets: how many ControlNets are loaded (roles <c>controlnet</c>, <c>controlnet:2</c>,
    /// ...); condition k runs ControlNet k, or the only one for every condition. Absent for a single UNet ControlNet (one condition, per batch
    /// row); a UNet multi-ControlNet set has it with <see cref="ControlPerRowConfigKey"/>.
    /// </summary>
    public const string ControlNetsConfigKey = "controlNets";

    /// <summary>Config key of the ControlNet component of FLUX ControlNets: the control modes of each ControlNet (0 for single-mode ones).</summary>
    public const string ControlModesConfigKey = "controlModes";

    /// <summary>
    /// Config key of the ControlNet component of a UNet multi-ControlNet set (with <see cref="ControlNetsConfigKey"/> K &gt; 1): true when the
    /// K conditions are inputs per batch row, not per run: <see cref="ControlImage"/> [N, 3·K, H, W] (each row's K control images, channels
    /// concatenated) and <see cref="ControlScale"/> [N, K]; ControlNet k runs on condition k and the residuals are summed (diffusers'
    /// <c>MultiControlNetModel</c>).
    /// </summary>
    public const string ControlPerRowConfigKey = "controlPerRow";

    /// <summary>
    /// Dimension name (<c>AdapterOptions.Dimensions</c>): control conditions per run of a FLUX <see cref="DenoiseControl"/> (absent or 0: one per
    /// loaded ControlNet).
    /// </summary>
    public const string Controls = "controls";

    /// <summary>Input of <see cref="TextEncode"/>: token ids.</summary>
    public const string Tokens = "tokens";

    /// <summary>
    /// Optional input of the text graphs: f32 [L], 1 for the prompt's tokens (with its end token) and 0 for the padding, for encoders run
    /// with the prompt's attention mask (Chroma's T5).
    /// </summary>
    public const string TokenMask = "token_mask";

    /// <summary>
    /// Optional input of <see cref="Denoise"/>: f32 [N, L], 1 for the conditioning rows the image may attend to and 0 for masked text
    /// padding (Chroma: the prompt's tokens and <see cref="DiffusionConfigKeys.ContextMaskPadding"/> padding tokens).
    /// </summary>
    public const string ContextMask = "context_mask";

    /// <summary>Output of <see cref="TextEncode"/>: per-token conditioning.</summary>
    public const string Hidden = "hidden";

    /// <summary>Optional output of <see cref="TextEncode"/> / <see cref="TextEncode2"/>: pooled (projected) text embedding; input of denoisers with added conditioning.</summary>
    public const string Pooled = "pooled";

    /// <summary>Input of guidance-distilled denoisers: the guidance scale per batch row (replaces classifier-free guidance).</summary>
    public const string Guidance = "guidance";

    /// <summary>The role of a second text-encoder component (FLUX's T5 encoder, with <see cref="TextEncode2"/>).</summary>
    public const string SecondTextEncoderRole = "text-encoder-2";

    /// <summary>The role of the tokenizer of the second text encoder when it has its own vocabulary (FLUX's T5).</summary>
    public const string SecondTokenizerRole = "tokenizer-2";

    /// <summary>The role of a third text-encoder component (SD3's T5 encoder, with <see cref="TextEncode3"/>).</summary>
    public const string ThirdTextEncoderRole = "text-encoder-3";

    /// <summary>The role of the tokenizer of the third text encoder (SD3's T5).</summary>
    public const string ThirdTokenizerRole = "tokenizer-3";

    /// <summary>Input of denoisers with added conditioning: original size, crop offset and target size per batch row.</summary>
    public const string SizeConditions = "size_conditions";

    /// <summary>Latents: input of <see cref="Denoise"/> and <see cref="VaeDecode"/>, output of <see cref="VaeEncode"/>.</summary>
    public const string Latent = "latent";

    /// <summary>Input of <see cref="Denoise"/>: the model timestep per batch row.</summary>
    public const string Timestep = "timestep";

    /// <summary>Input of <see cref="Denoise"/>: the text conditioning per batch row.</summary>
    public const string Context = "context";

    /// <summary>Output of <see cref="Denoise"/>.</summary>
    public const string Prediction = "prediction";

    /// <summary>Images: output of <see cref="VaeDecode"/>, input of <see cref="VaeEncode"/>.</summary>
    public const string Image = "image";

    /// <summary>The symbolic batch axis of the denoiser and VAE graphs.</summary>
    public const string BatchSymbol = "N";

    /// <summary>
    /// Optional input of <see cref="Denoise"/> for editing models (FLUX.1 Kontext, FLUX.2): f32 [R, C, h, w], the model latents of R reference
    /// images (<see cref="ImageGenerationRequest.ReferenceImages"/>, resized to the output size and encoded by <see cref="VaeEncode"/>), whose
    /// tokens the transformer attends to beside the image's. The denoiser is built for R with the <see cref="References"/> dimension.
    /// </summary>
    public const string ReferenceLatent = "reference_latent";

    /// <summary>
    /// Optional input of <see cref="Denoise"/> for UNets with extra input channels (<see cref="DiffusionConfigKeys.ConditionMode"/>:
    /// InstructPix2Pix's image latents, the inpainting UNets' mask and masked-image latents): f32 [N, E, h, w], concatenated to the
    /// <see cref="Latent"/> input along the channels inside the graph.
    /// </summary>
    public const string ConditionLatent = "condition_latent";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): reference images of an editing denoiser (absent or 0: none).</summary>
    public const string References = "references";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): image height in pixels.</summary>
    public const string Height = "height";

    /// <summary>Dimension name (<c>AdapterOptions.Dimensions</c>): image width in pixels.</summary>
    public const string Width = "width";
}
