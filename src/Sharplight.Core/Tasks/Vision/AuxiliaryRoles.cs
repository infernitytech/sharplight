namespace Sharplight.Vision;

/// <summary>Auxiliary source roles understood by adapters.</summary>
public static class AuxiliaryRoles
{
    /// <summary>A separate vision tower file (llama.cpp's "mmproj").</summary>
    public const string Mmproj = "mmproj";

    /// <summary>
    /// A separate audio tower file for chat audio input (openbmb's MiniCPM-o audio GGUF, <c>audio/*-audio-F16.gguf</c> beside the text GGUF): its
    /// <c>decoder.audio.*</c> keys, mel filter bank and <c>audio.*</c> weights join the language model's (<c>LlmModel.SupportsAudio</c>).
    /// </summary>
    public const string Audio = "audio";

    /// <summary>A speculative-decoding drafter trained for the primary model (an EAGLE-3 checkpoint); it becomes the model's draft graph.</summary>
    public const string Draft = "draft";

    /// <summary>The decoder of an audio codec that turns the codec tokens a speech language model generates into a waveform (OuteTTS's WavTokenizer).</summary>
    public const string Vocoder = "vocoder";

    /// <summary>
    /// The (first) text encoder of an image generator distributed without it (FLUX's CLIP-L next to a transformer-only file); the same
    /// name as the component role.
    /// </summary>
    public const string TextEncoder = "text-encoder";

    /// <summary>The second text encoder of an image generator distributed without it (FLUX's T5-XXL, SD3's CLIP-G).</summary>
    public const string SecondTextEncoder = "text-encoder-2";

    /// <summary>The third text encoder of an image generator distributed without it (SD3's T5-XXL).</summary>
    public const string ThirdTextEncoder = "text-encoder-3";

    /// <summary>The autoencoder of an image generator distributed without it (FLUX's 16-channel VAE).</summary>
    public const string Vae = "vae";

    /// <summary>The audio autoencoder of a video generator with sound distributed without it (MiniMax H3's <c>minimax_h3_audio_vae_fp32.safetensors</c>).</summary>
    public const string AudioVae = "audio-vae";

    /// <summary>
    /// A low-rank adaptation (LoRA) merged into the primary's weights at load (<see cref="Models.IWeightPatch"/>). Several LoRAs take
    /// distinct roles that start with this name (<c>lora</c>, <c>lora:2</c>, ...); a <c>@scale</c> suffix sets the strength (default 1,
    /// e.g. <c>lora@0.8</c>, see <see cref="Models.WeightPatches.Scale"/>).
    /// </summary>
    public const string Lora = "lora";

    /// <summary>A second denoiser of a two-expert model (Wan 2.2 A14B: the low-noise transformer beside the high-noise one).</summary>
    public const string SecondTransformer = "transformer-2";

    /// <summary>The image encoder whose states condition a video model (Wan 2.1 I2V / FLF2V: CLIP ViT-H/14 with its image processor).</summary>
    public const string ImageEncoder = "image-encoder";

    /// <summary>
    /// A tiny autoencoder for an image generator's latents (TAESD: taesd, taesdxl, taesd3, taef1), kept as the model's
    /// <c>tiny-vae</c> component beside its VAE for fast previews and decodes (<c>ImageGenerationOptions.TinyAutoencoder</c>).
    /// </summary>
    public const string TinyVae = "tiny-vae";

    /// <summary>
    /// A ControlNet for a UNet image generator (SD 1.x / SDXL), FLUX.1 or SD3, kept as the model's <c>controlnet</c> component: it conditions the
    /// denoiser on a control image (<c>ImageGenerationRequest.ControlImage</c>). All of them take further ControlNets of a multi-ControlNet set by
    /// roles <c>controlnet:2</c>, <c>controlnet:3</c>, ... (<c>ImageGenerationRequest.Controls</c>).
    /// </summary>
    public const string ControlNet = "controlnet";

    /// <summary>
    /// The text-line recognizer of a text detector (PaddleOCR PP-OCRv5: the <c>_rec</c> checkpoint beside a <c>_det</c> one); detector and
    /// recognizer together are a page OCR model.
    /// </summary>
    public const string TextRecognizer = "text-recognizer";

    /// <summary>
    /// The text-line orientation classifier of a page OCR model (PaddleOCR's <c>use_textline_orientation</c>: PP-LCNet_x1_0_textline_ori beside a PP-OCR detector,
    /// #806): every cropped line it scores as upside down is turned by 180 degrees before it is read.
    /// </summary>
    public const string TextLineOrientation = "text-line-orientation";

    /// <summary>
    /// A chat model's speech token generator, loaded beside it as a model of its own (<see cref="Models.IModelImporter.FindPairedModels"/>, #1058): MiniCPM-o 4.5's
    /// <c>tts/MiniCPM-o-4_5-tts-*.gguf</c>, which turns the language model's hidden states into S3 speech tokens.
    /// </summary>
    public const string SpeechGenerator = "speech-generator";

    /// <summary>
    /// The decoder of a chat model's speech tokens, loaded beside it as a model of its own (<see cref="Models.IModelImporter.FindPairedModels"/>, #1058): MiniCPM-o 4.5's
    /// <c>token2wav-gguf/</c> set (S3 tokens → 24 kHz audio, its prompt caches are the voices).
    /// </summary>
    public const string SpeechDecoder = "speech-decoder";
}
