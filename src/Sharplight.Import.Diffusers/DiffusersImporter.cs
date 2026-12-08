using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// Importer for diffusion image models: Stable Diffusion 1.x / 2.x / XL (diffusers pipeline folders, original-layout single-file
/// <c>.safetensors</c> checkpoints, PyTorch <c>.ckpt</c> checkpoints read with the restricted unpickler, stable-diffusion.cpp GGUF files)
/// translated into the canonical <c>latent_diffusion</c> source, and the diffusion transformers FLUX.1, SD3 / SD3.5 and Chroma (diffusers
/// folders, original-name single files and transformer-only GGUF files) translated into the canonical <c>flux</c>, <c>sd3</c>,
/// <c>chroma</c>, <c>zimage</c> and <c>qwen_image</c> sources; plus the stand-alone component files that come with transformer-only checkpoints (CLIP and T5 text encoders,
/// VAEs), which open as component sources and are found beside the transformer (<see cref="FindCompanions"/>). The
/// <c>LatentDiffusionAdapter</c>, <c>FluxAdapter</c>, <c>Sd3Adapter</c> and <c>ChromaAdapter</c> of Sharplight.Core build the
/// image-generation models.
/// <para>
/// Single-file and GGUF checkpoints share their containers with LLM checkpoints; this importer claims them by content (a
/// <c>model.diffusion_model.</c> UNet) and ranks above the generic importers (<see cref="Priority"/>).
/// </para>
/// </summary>
/// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
public sealed class DiffusersImporter(TorchCheckpointOptions? torch = null) : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = ModelFormats.Diffusers;

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 10;

    /// <inheritdoc/>
    /// <remarks>
    /// Also claims single-file checkpoints of the diffusion transformers that are not supported yet (Qwen-Image, video DiTs, ...), which
    /// <see cref="Open"/> rejects by name, instead of leaving them to an importer that would fail on an unknown architecture.
    /// </remarks>
    public bool CanOpen(string path)
        => DiffusersFolder.IsFolder(path) || MiniMaxH3VideoVaeCheckpoint.IsFolder(path) || ComponentFolder.WeightsFile(path) is not null || SingleFileCheckpoint.Kind(path, torch) is not null || DiffusionTransformerCheckpoint.FamilyOf(path) is not null;

    /// <summary>Opens a diffusers folder, a single-file checkpoint, a transformer-only FLUX file or a stand-alone component file.</summary>
    /// <param name="path">The pipeline folder, or a <c>.safetensors</c> / <c>.ckpt</c> / <c>.gguf</c> checkpoint.</param>
    /// <returns>The canonical source; it owns the memory-mapped files.</returns>
    /// <exception cref="NotSupportedException">The model is not a supported diffusion model (e.g. a diffusion transformer other than FLUX.1, not supported yet).</exception>
    public ModelSource Open(string path)
    {
        if (MiniMaxH3VideoVaeCheckpoint.IsFolder(path))
        {
            return MiniMaxH3VideoVaeCheckpoint.OpenFolder(path, torch);
        }

        if (ComponentFolder.WeightsFile(path) is { } componentFile)
        {
            return Open(componentFile);
        }

        if (Directory.Exists(path))
        {
            return DiffusersFolder.Open(path, torch);
        }

        string? kind = SingleFileCheckpoint.Kind(path, torch);
        string? family = DiffusionTransformerCheckpoint.FamilyOf(path);
        bool supported = (kind == FluxConfig.Architecture && family?.StartsWith("FLUX", StringComparison.Ordinal) == true)
            || (kind == Sd3Config.Architecture && family?.StartsWith("Stable Diffusion 3", StringComparison.Ordinal) == true)
            || kind == ChromaConfig.Architecture || kind == ZImageConfig.Architecture || kind == WanConfig.Architecture || kind == HunyuanVideoFolder.Architecture || kind == LtxFolder.Architecture
            || kind == CogVideoXFolder.Architecture
            || kind == QwenImageConfig.Architecture || kind == QwenImage21Config.Architecture || kind == Flux2Config.Architecture
            || kind == Krea2Config.Architecture || kind == ControlNetCheckpoint.Architecture || kind == MiniMaxH3Config.Architecture
            || kind == MiniMaxH3TextEncoderCheckpoint.Kind;
        if (family is not null && !supported)
        {
            throw new NotSupportedException($"Not supported yet: {family}. Sharplight generates images with the Stable Diffusion UNet models "
                + $"(SD 1.x, SD 2.x, SDXL), SD3 / SD3.5, FLUX.1, Chroma, Z-Image and Qwen-Image, and video with Wan; {Path.GetFileName(path)} is another diffusion-transformer model.");
        }

        return kind switch
        {
            FluxConfig.Architecture or ChromaConfig.Architecture => FluxCheckpoint.Open(path, torch),
            Sd3Config.Architecture => Sd3Checkpoint.Open(path, torch),
            ZImageConfig.Architecture => ZImageCheckpoint.Open(path, torch),
            QwenImageConfig.Architecture => QwenImageCheckpoint.Open(path, torch),
            QwenImage21Config.Architecture => QwenImage21Checkpoint.Open(path, torch),
            Flux2Config.Architecture => Flux2Checkpoint.Open(path, torch),
            Krea2Config.Architecture => Krea2Checkpoint.Open(path, torch),
            LoraCheckpoint.Architecture => LoraCheckpoint.Open(path, torch),
            TinyAutoencoderCheckpoint.Architecture => TinyAutoencoderCheckpoint.Open(path, torch),
            ControlNetCheckpoint.Architecture => ControlNetCheckpoint.Open(path, torch),
            WanConfig.Architecture => WanCheckpoint.Open(path, torch),
            MiniMaxH3Config.Architecture => MiniMaxH3Checkpoint.Open(path, torch),
            MiniMaxH3TextEncoderCheckpoint.Kind => MiniMaxH3TextEncoderCheckpoint.Open(path, torch),
            HunyuanVideoFolder.Architecture => HunyuanVideoCheckpoint.Open(path, torch),
            CogVideoXFolder.Architecture => CogVideoXCheckpoint.Open(path, torch),
            LtxFolder.Architecture => LtxCheckpoint.Open(path, torch),
            ComponentCheckpoint.ClipArchitecture or ComponentCheckpoint.AutoencoderArchitecture or ComponentCheckpoint.T5Architecture
                or ComponentCheckpoint.WanAutoencoderArchitecture => ComponentCheckpoint.Open(path, torch),
            _ => SingleFileCheckpoint.Open(path, torch),
        };
    }

    /// <summary>The companion files a transformer-only FLUX / SD3 file needs (<see cref="DiffusionCompanions.Describe"/>).</summary>
    /// <param name="path">The model file.</param>
    public IReadOnlyList<CompanionFile> DescribeCompanions(string path)
    {
        string? kind = File.Exists(path) ? SingleFileCheckpoint.Kind(path, torch) : null;
        return kind switch
        {
            FluxConfig.Architecture => DiffusionCompanions.Describe(CompanionFamily.Flux),
            ChromaConfig.Architecture => DiffusionCompanions.Describe(CompanionFamily.Chroma),
            ZImageConfig.Architecture => DiffusionCompanions.Describe(CompanionFamily.ZImage),
            QwenImageConfig.Architecture => DiffusionCompanions.Describe(CompanionFamily.QwenImage),
            QwenImage21Config.Architecture => DiffusionCompanions.Describe(CompanionFamily.QwenImage21),
            Flux2Config.Architecture => DiffusionCompanions.Describe(Flux2Checkpoint.IsDev(path, torch) ? CompanionFamily.Flux2Dev : CompanionFamily.Flux2),
            Krea2Config.Architecture => DiffusionCompanions.Describe(CompanionFamily.Krea2),
            MiniMaxH3Config.Architecture => DiffusionCompanions.Describe(CompanionFamily.MiniMaxH3),
            Sd3Config.Architecture => DiffusionCompanions.Describe(CompanionFamily.Sd3),
            _ => [],
        };
    }

    /// <summary>The text encoders and VAE a transformer-only FLUX / SD3 file needs, found beside it (<see cref="DiffusionCompanions"/>).</summary>
    /// <param name="path">The model file.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string path)
    {
        string? kind = File.Exists(path) ? SingleFileCheckpoint.Kind(path, torch) : null;
        return kind switch
        {
            FluxConfig.Architecture => DiffusionCompanions.Find(path, CompanionFamily.Flux),
            ChromaConfig.Architecture => DiffusionCompanions.Find(path, CompanionFamily.Chroma),
            ZImageConfig.Architecture => DiffusionCompanions.Find(path, CompanionFamily.ZImage),
            QwenImageConfig.Architecture => DiffusionCompanions.Find(path, CompanionFamily.QwenImage),
            QwenImage21Config.Architecture => DiffusionCompanions.Find(path, CompanionFamily.QwenImage21),
            Flux2Config.Architecture => DiffusionCompanions.Find(path, Flux2Checkpoint.IsDev(path, torch) ? CompanionFamily.Flux2Dev : CompanionFamily.Flux2),
            Krea2Config.Architecture => DiffusionCompanions.Find(path, CompanionFamily.Krea2),
            MiniMaxH3Config.Architecture => DiffusionCompanions.Find(path, CompanionFamily.MiniMaxH3),
            Sd3Config.Architecture => DiffusionCompanions.Find(path, CompanionFamily.Sd3),
            _ => new Dictionary<string, string>(),
        };
    }

    /// <inheritdoc/>
    public PipelineSupport? ClassifyPipeline(string pipelineClass, IReadOnlyCollection<string> components)
    {
        ArgumentNullException.ThrowIfNull(pipelineClass);
        ArgumentNullException.ThrowIfNull(components);
        if (!pipelineClass.EndsWith("Pipeline", StringComparison.Ordinal))
        {
            return null;
        }

        return pipelineClass switch
        {
            "StableDiffusionPipeline" or "StableDiffusionImg2ImgPipeline" or "StableDiffusionInpaintPipeline" or "StableDiffusionXLPipeline"
                or "StableDiffusionXLImg2ImgPipeline" or "StableDiffusionXLInpaintPipeline" or "FluxPipeline" or "WanPipeline" or "WanImageToVideoPipeline" or "LTXPipeline" or "HunyuanVideoPipeline" or "CogVideoXPipeline" or "CogVideoXImageToVideoPipeline" or "MochiPipeline"
                or "StableDiffusion3Pipeline" or "StableDiffusion3Img2ImgPipeline" or "StableDiffusion3InpaintPipeline" or "ChromaPipeline"
                or "ChromaImg2ImgPipeline" or "ZImagePipeline" or "ZImageImg2ImgPipeline" or "QwenImagePipeline" or "QwenImageImg2ImgPipeline" or "QwenImage21Pipeline" or "Flux2KleinPipeline" or "Flux2Pipeline" or "FluxKontextPipeline"
                or "Krea2Pipeline" or "StableAudioPipeline"
                or "QwenImageInpaintPipeline" or "QwenImageEditPipeline" or "QwenImageEditPlusPipeline" or "StableDiffusionInstructPix2PixPipeline"
                => components.Contains("unet") || components.Contains("transformer") ? new PipelineSupport(true) : new PipelineSupport(false, $"Not supported yet: {pipelineClass} has no UNet or transformer."),
            _ => new PipelineSupport(false, $"Not supported yet: {Describe(pipelineClass)}. Sharplight loads the Stable Diffusion 1.x / 2.x / XL / 3, FLUX.1, Chroma, Z-Image, Qwen-Image, Qwen-Image 2.1, FLUX.2 Klein, Krea 2, Wan 2.1 / 2.2, LTX-Video, HunyuanVideo, CogVideoX, Mochi 1 and Stable Audio Open pipelines."),
        };
    }

    private static string Describe(string pipelineClass)
    {
        string name = pipelineClass[..^"Pipeline".Length];
        return name switch
        {
            "AuraFlow" => "AuraFlow",
            "PixArtSigma" or "PixArtAlpha" => "PixArt",
            "HunyuanVideo" => "HunyuanVideo",
            "CogVideoX" => "CogVideoX",
            "LTX" => "LTX-Video",
            "Kandinsky" or "Kandinsky3" => "Kandinsky",
            _ => $"the {pipelineClass} diffusers pipeline",
        };
    }
}
