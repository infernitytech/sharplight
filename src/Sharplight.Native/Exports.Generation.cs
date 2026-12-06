using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.ThreeD;
using Sharplight.VideoEnhancement;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>The generation functions of <c>include/sharplight.h</c> (#1488): image generation, video generation and enhancement, 3D generation.</summary>
internal static unsafe partial class Exports
{
    /// <summary>Flags <c>SHARPLIGHT_GENERATE_*</c>.</summary>
    private const uint GenerateSeed = 1;
    private const uint GenerateTinyAutoencoder = 2;

    /// <summary>Flags <c>SHARPLIGHT_VIDEO_*</c> of the video generation options.</summary>
    private const uint VideoDynamicGuidance = 4;
    private const uint VideoNoDynamicGuidance = 8;
    private const uint VideoTiledDecode = 16;
    private const uint VideoNoTiledDecode = 32;

    /// <summary>Flags <c>SHARPLIGHT_MESH_*</c> of the 3D generation options.</summary>
    private const uint MeshRemoveBackground = 2;
    private const uint MeshKeepBackground = 4;
    private const uint MeshGlb = 8;

    /// <summary>Flags <c>SHARPLIGHT_IMAGE_GENERATION_*</c> of the image generation info.</summary>
    internal const uint ImageGenerationGuidance = 1;
    internal const uint ImageGenerationImageGuidance = 2;
    internal const uint ImageGenerationAestheticScore = 4;
    internal const uint ImageGenerationTinyAutoencoder = 8;
    internal const uint ImageGenerationControl = 16;
    internal const uint ImageGenerationInpaintingControl = 32;
    internal const uint ImageGenerationControlEncoding = 64;

    /// <summary>Flags <c>SHARPLIGHT_VIDEO_GENERATION_*</c> of the video generation info.</summary>
    internal const uint VideoGenerationImage = 1;
    internal const uint VideoGenerationRequiresImage = 2;
    internal const uint VideoGenerationLastImage = 4;
    internal const uint VideoGenerationDynamicGuidance = 8;

    /// <summary>Flags <c>SHARPLIGHT_MESH_GENERATION_*</c> of the 3D generation result and info.</summary>
    internal const uint MeshPointCloud = 1;
    internal const uint MeshImage = 2;
    internal const uint MeshPrompt = 4;
    internal const uint MeshColors = 8;
    internal const uint MeshDiffusion = 16;

    /// <summary>Images or views of one call at most: a garbage count must not read through the host's memory.</summary>
    private const nuint MaxImages = 1 << 16;

    /// <summary>Images of one image generation call at most.</summary>
    private const int MaxGeneratedImages = 64;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_image_generation_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetImageGenerationInfo(nint model, nint* info, byte** error)
    {
        return Guard(error, info, "info", () => OnModel(model, (e, m) => *info = e.OnTask<IImageGenerator, nint>(m, ModelKinds.ImageGeneration,
            CancellationToken.None, (generator, _) => (nint)NativeGenerationResults.Info(generator))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_generate_image", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGenerateImage(nint model, byte* prompt, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var text = Utf8.Read(prompt, "prompt") ?? throw NativeApiException.InvalidArgument("prompt is NULL.");
            var read = options == null ? default : ReadSized<NativeImageGenerationOptions>(options, *(uint*)options, "sharplight_image_generation_options");
            var (request, generation) = ImageGeneration(text, read);
            var progress = new GenerationProgressSink(read.OnProgress, read.UserData);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IImageGenerator, nint>(m, ModelKinds.ImageGeneration, cancellation, (generator, token) =>
            {
                CheckImageGeneration(request, generation, generator.Capabilities);
                return NativeGeneration.Image(generator, request, generation, progress, started, output, token);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_video_generation_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetVideoGenerationInfo(nint model, nint* info, byte** error)
    {
        return Guard(error, info, "info", () => OnModel(model, (e, m) => *info = e.OnTask<IVideoGenerator, nint>(m, ModelKinds.VideoGeneration,
            CancellationToken.None, (generator, _) => (nint)NativeGenerationResults.Info(generator))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_generate_video", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGenerateVideo(nint model, byte* prompt, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var text = Utf8.Read(prompt, "prompt") ?? throw NativeApiException.InvalidArgument("prompt is NULL.");
            var read = options == null ? default : ReadSized<NativeVideoGenerationOptions>(options, *(uint*)options, "sharplight_video_generation_options");
            var (request, generation) = VideoGeneration(text, read);
            var progress = new GenerationProgressSink(read.OnProgress, read.UserData);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IVideoGenerator, nint>(m, ModelKinds.VideoGeneration, cancellation, (generator, token) =>
            {
                var capabilities = generator.Capabilities;
                if (request.Image is not null && !capabilities.SupportsImage)
                {
                    throw NativeApiException.InvalidArgument("options.image is set, but the model generates from text only.");
                }

                if (request.Image is null && capabilities.RequiresImage)
                {
                    throw NativeApiException.InvalidArgument("The model is an image-to-video model: options.image is required.");
                }

                if (request.LastImage is not null && !capabilities.SupportsLastImage)
                {
                    throw NativeApiException.InvalidArgument("options.last_image is set, but the model takes no last frame.");
                }

                return NativeGeneration.Video(generator, request, generation, progress, started, output, token);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_video_enhancement_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetVideoEnhancementInfo(nint model, nint* info, byte** error)
    {
        return Guard(error, info, "info", () => OnModel(model, (e, m) => *info = e.OnTask<IVideoEnhancer, nint>(m, ModelKinds.VideoEnhancement,
            CancellationToken.None, (enhancer, _) => (nint)NativeGenerationResults.Info(enhancer))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_enhance_video", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEnhanceVideo(nint model, void* frames, nuint frameCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            if (frameCount == 0)
            {
                throw NativeApiException.InvalidArgument("frame_count is 0: there is nothing to enhance.");
            }

            var images = ReadImages(frames, frameCount, "frames");
            for (int i = 1; i < images.Length; i++)
            {
                if (images[i].Width != images[0].Width || images[i].Height != images[0].Height)
                {
                    throw NativeApiException.InvalidArgument(
                        $"frames[{i}] is {images[i].Width} x {images[i].Height}, frames[0] {images[0].Width} x {images[0].Height}: all frames must be of one size.");
                }
            }

            var read = options == null ? default : ReadSized<NativeVideoEnhancementOptions>(options, *(uint*)options, "sharplight_video_enhancement_options");
            var enhancement = VideoEnhancement(read);
            var request = new VideoEnhancementRequest { Frames = images, FramesPerSecond = read.FramesPerSecond > 0 ? read.FramesPerSecond : null };
            var progress = new GenerationProgressSink(read.OnProgress, read.UserData);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IVideoEnhancer, nint>(m, ModelKinds.VideoEnhancement, cancellation, (enhancer, token)
                => NativeGeneration.Enhance(enhancer, request, enhancement, progress, started, output, token)));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_mesh_generation_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetMeshGenerationInfo(nint model, nint* info, byte** error)
    {
        return Guard(error, info, "info", () => OnModel(model, (e, m) => *info = e.OnTask<IMeshGenerator, nint>(m, ModelKinds.ThreeDGeneration,
            CancellationToken.None, (generator, _) => (nint)NativeGenerationResults.Info(generator))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_generate_mesh", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGenerateMesh(nint model, void* views, nuint viewCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadViews(views, viewCount);
            var read = options == null ? default : ReadSized<NativeMeshGenerationOptions>(options, *(uint*)options, "sharplight_mesh_generation_options");
            var (prompt, generation) = MeshGeneration(read);
            if (inputs.Length == 0 && prompt is null)
            {
                throw NativeApiException.InvalidArgument("There are no views and no options.prompt: nothing to generate from.");
            }

            var request = new MeshGenerationRequest { Views = inputs, Prompt = prompt };
            bool glb = (read.Flags & MeshGlb) != 0;
            var progress = new GenerationProgressSink(read.OnProgress, read.UserData);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IMeshGenerator, nint>(m, ModelKinds.ThreeDGeneration, cancellation, (generator, token) =>
            {
                var capabilities = generator.Capabilities;
                if (inputs.Length > 0 && !capabilities.SupportsImage)
                {
                    throw NativeApiException.InvalidArgument("views are given, but the model generates from a prompt only.");
                }

                if (inputs.Length > capabilities.MaxImages)
                {
                    throw NativeApiException.InvalidArgument($"view_count {inputs.Length} is more than the model's {capabilities.MaxImages} view(s) per call.");
                }

                if (prompt is not null && !capabilities.SupportsPrompt)
                {
                    throw NativeApiException.InvalidArgument("options.prompt is set, but the model takes no prompt.");
                }

                if (inputs.Length == 0 && capabilities.SupportsImage && !capabilities.SupportsPrompt)
                {
                    throw NativeApiException.InvalidArgument("view_count is 0, but the model generates from images.");
                }

                return NativeGeneration.Mesh(generator, request, generation, glb, output, progress, started, token);
            }));
        });
    }

    /// <summary>Reads <c>sharplight_image_generation_options</c> into a request and options; every value is checked here.</summary>
    private static (ImageGenerationRequest Request, ImageGenerationOptions Options) ImageGeneration(string prompt, NativeImageGenerationOptions read)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~(GenerateSeed | GenerateTinyAutoencoder)) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        CheckSize(read.Width, read.Height);
        CheckNotNegative(read.Steps, "options.steps");
        CheckNotNegative(read.PreviewInterval, "options.preview_interval");
        if (read.Count is < 0 or > MaxGeneratedImages)
        {
            throw NativeApiException.InvalidArgument($"options.count {read.Count} is not between 0 and {MaxGeneratedImages} (0 = 1).");
        }

        CheckScale(read.GuidanceScale, "options.guidance_scale");
        CheckScale(read.ImageGuidanceScale, "options.image_guidance_scale");
        CheckScale(read.AestheticScore, "options.aesthetic_score");
        CheckScale(read.NegativeAestheticScore, "options.negative_aesthetic_score");
        CheckFraction(read.Strength, "options.strength");
        CheckFraction(read.RefinerStart, "options.refiner_start");
        if (read.Mask != null && read.Image == null)
        {
            throw NativeApiException.InvalidArgument("options.mask is set without options.image: inpainting needs the image to paint into.");
        }

        var image = read.Image == null ? null : NativeImages.Read(read.Image, "options.image");
        var mask = read.Mask == null ? null : NativeImages.Read(read.Mask, "options.mask");
        if (mask is not null && (mask.Width != image!.Width || mask.Height != image.Height))
        {
            throw NativeApiException.InvalidArgument($"options.mask is {mask.Width} x {mask.Height}, options.image {image.Width} x {image.Height}: they must be of one size.");
        }

        var references = read.ReferenceImageCount == 0 ? null : ReadImages(read.ReferenceImages, read.ReferenceImageCount, "options.reference_images");
        var negative = Utf8.Read(read.NegativePrompt, "options.negative_prompt");
        var sampler = Utf8.Read(read.Sampler, "options.sampler");
        var request = new ImageGenerationRequest
        {
            Prompt = prompt,
            NegativePrompt = string.IsNullOrEmpty(negative) ? null : negative,
            Image = image,
            Mask = mask,
            Strength = read.Strength > 0 ? read.Strength : null,
            ReferenceImages = references,
            Controls = ReadControls(read.Controls, read.ControlCount, image),
        };
        var options = new ImageGenerationOptions
        {
            Width = read.Width > 0 ? read.Width : null,
            Height = read.Height > 0 ? read.Height : null,
            Steps = read.Steps > 0 ? read.Steps : null,
            GuidanceScale = read.GuidanceScale > 0 ? read.GuidanceScale : null,
            ImageGuidanceScale = read.ImageGuidanceScale > 0 ? read.ImageGuidanceScale : null,
            Seed = (read.Flags & GenerateSeed) != 0 ? unchecked((long)read.Seed) : null,
            Count = read.Count > 0 ? read.Count : 1,
            Sampler = string.IsNullOrWhiteSpace(sampler) ? null : sampler,
            PreviewInterval = read.OnProgress == null ? 0 : read.PreviewInterval,
            AestheticScore = read.AestheticScore > 0 ? read.AestheticScore : null,
            NegativeAestheticScore = read.NegativeAestheticScore > 0 ? read.NegativeAestheticScore : null,
            RefinerStart = read.RefinerStart > 0 ? read.RefinerStart : null,
            TinyAutoencoder = (read.Flags & GenerateTinyAutoencoder) != 0,
        };
        return (request, options);
    }

    /// <summary>Refuses inputs the loaded model cannot use instead of ignoring them.</summary>
    private static void CheckImageGeneration(ImageGenerationRequest request, ImageGenerationOptions options, ImageGenerationCapabilities capabilities)
    {
        int references = request.ReferenceImages?.Count ?? 0;
        if (references > capabilities.MaxReferenceImages)
        {
            throw NativeApiException.InvalidArgument(capabilities.MaxReferenceImages == 0
                ? "options.reference_images are set, but the model takes no reference images."
                : $"options.reference_image_count {references} is more than the model's {capabilities.MaxReferenceImages}.");
        }

        if (request.Controls is { Count: > 0 } && !capabilities.SupportsControl)
        {
            throw NativeApiException.InvalidArgument("options.controls are set, but the model was loaded without a ControlNet.");
        }

        if (options.TinyAutoencoder && !capabilities.SupportsTinyAutoencoder)
        {
            throw NativeApiException.InvalidArgument("SHARPLIGHT_GENERATE_TINY_AUTOENCODER is set, but the model has no tiny autoencoder.");
        }

        if (options.ImageGuidanceScale is not null && !capabilities.SupportsImageGuidance)
        {
            throw NativeApiException.InvalidArgument("options.image_guidance_scale is set, but the model is no instruction editing model.");
        }

        if ((options.AestheticScore ?? options.NegativeAestheticScore) is not null && !capabilities.SupportsAestheticScore)
        {
            throw NativeApiException.InvalidArgument("options.aesthetic_score is set, but the model takes no aesthetic score.");
        }
    }

    /// <summary>Reads <c>sharplight_video_generation_options</c> into a request and options; every value is checked here.</summary>
    private static (VideoGenerationRequest Request, VideoGenerationOptions Options) VideoGeneration(string prompt, NativeVideoGenerationOptions read)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        const uint known = GenerateSeed | VideoDynamicGuidance | VideoNoDynamicGuidance | VideoTiledDecode | VideoNoTiledDecode;
        if ((read.Flags & ~known) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        var dynamic = Toggle(read.Flags, VideoDynamicGuidance, VideoNoDynamicGuidance, "SHARPLIGHT_VIDEO_DYNAMIC_GUIDANCE");
        var tiled = Toggle(read.Flags, VideoTiledDecode, VideoNoTiledDecode, "SHARPLIGHT_VIDEO_TILED_DECODE");
        CheckSize(read.Width, read.Height);
        CheckNotNegative(read.Frames, "options.frames");
        CheckNotNegative(read.Steps, "options.steps");
        CheckNotNegative(read.PreviewInterval, "options.preview_interval");
        CheckScale(read.GuidanceScale, "options.guidance_scale");
        CheckScale(read.GuidanceScale2, "options.guidance_scale_2");
        CheckRate(read.FramesPerSecond);
        var negative = Utf8.Read(read.NegativePrompt, "options.negative_prompt");
        var sampler = Utf8.Read(read.Sampler, "options.sampler");
        var request = new VideoGenerationRequest
        {
            Prompt = prompt,
            NegativePrompt = string.IsNullOrEmpty(negative) ? null : negative,
            Image = read.Image == null ? null : NativeImages.Read(read.Image, "options.image"),
            LastImage = read.LastImage == null ? null : NativeImages.Read(read.LastImage, "options.last_image"),
        };
        var options = new VideoGenerationOptions
        {
            Width = read.Width > 0 ? read.Width : null,
            Height = read.Height > 0 ? read.Height : null,
            Frames = read.Frames > 0 ? read.Frames : null,
            FramesPerSecond = read.FramesPerSecond > 0 ? read.FramesPerSecond : null,
            Steps = read.Steps > 0 ? read.Steps : null,
            GuidanceScale = read.GuidanceScale > 0 ? read.GuidanceScale : null,
            GuidanceScale2 = read.GuidanceScale2 > 0 ? read.GuidanceScale2 : null,
            DynamicGuidance = dynamic,
            TiledDecode = tiled,
            Seed = (read.Flags & GenerateSeed) != 0 ? unchecked((long)read.Seed) : null,
            Sampler = string.IsNullOrWhiteSpace(sampler) ? null : sampler,
            PreviewInterval = read.OnProgress == null ? 0 : read.PreviewInterval,
        };
        return (request, options);
    }

    /// <summary>Reads <c>sharplight_video_enhancement_options</c>; every value is checked here.</summary>
    private static VideoEnhancementOptions VideoEnhancement(NativeVideoEnhancementOptions read)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~GenerateSeed) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        CheckSize(read.Width, read.Height);
        CheckNotNegative(read.FramesPerBatch, "options.frames_per_batch");
        CheckScale(read.Scale, "options.scale");
        CheckRate(read.FramesPerSecond);
        var correction = read.ColorCorrection switch
        {
            0 => (VideoColorCorrection?)null,
            1 => VideoColorCorrection.None,
            2 => VideoColorCorrection.Wavelet,
            3 => VideoColorCorrection.AdaIn,
            _ => throw NativeApiException.InvalidArgument($"options.color_correction {read.ColorCorrection} is not a SHARPLIGHT_COLOR_CORRECTION_* value."),
        };
        return new VideoEnhancementOptions
        {
            Width = read.Width > 0 ? read.Width : null,
            Height = read.Height > 0 ? read.Height : null,
            Scale = read.Scale > 0 ? read.Scale : null,
            FramesPerBatch = read.FramesPerBatch > 0 ? read.FramesPerBatch : null,
            ColorCorrection = correction,
            Seed = (read.Flags & GenerateSeed) != 0 ? unchecked((long)read.Seed) : null,
        };
    }

    /// <summary>Reads <c>sharplight_mesh_generation_options</c>; every value is checked here.</summary>
    private static (string? Prompt, MeshGenerationOptions Options) MeshGeneration(NativeMeshGenerationOptions read)
    {
        if ((read.Flags & ~(GenerateSeed | MeshRemoveBackground | MeshKeepBackground | MeshGlb)) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        var removeBackground = Toggle(read.Flags, MeshRemoveBackground, MeshKeepBackground, "SHARPLIGHT_MESH_REMOVE_BACKGROUND");
        CheckNotNegative(read.Resolution, "options.resolution");
        CheckNotNegative(read.Steps, "options.steps");
        CheckScale(read.GuidanceScale, "options.guidance_scale");
        CheckFraction(read.ForegroundRatio, "options.foreground_ratio");
        var prompt = Utf8.Read(read.Prompt, "options.prompt");
        bool seeded = (read.Flags & GenerateSeed) != 0;
        var diffusion = read.Steps > 0 || read.GuidanceScale > 0 || seeded
            ? new MeshDiffusionOptions
            {
                Steps = read.Steps > 0 ? read.Steps : null,
                GuidanceScale = read.GuidanceScale > 0 ? read.GuidanceScale : null,
                Seed = seeded ? unchecked((long)read.Seed) : null,
            }
            : null;
        return (string.IsNullOrWhiteSpace(prompt) ? null : prompt, new MeshGenerationOptions
        {
            Resolution = read.Resolution > 0 ? read.Resolution : null,
            RemoveBackground = removeBackground,
            ForegroundRatio = read.ForegroundRatio > 0 ? read.ForegroundRatio : null,
            Diffusion = diffusion,
        });
    }

    /// <summary>
    /// Copies <paramref name="count"/> images of a host array: the elements are <c>sharplight_image</c> of the host's header, so the first one's
    /// <c>struct_size</c> is the array's stride.
    /// </summary>
    internal static RgbImage[] ReadImages(void* images, nuint count, string name)
    {
        if (count > MaxImages)
        {
            throw NativeApiException.InvalidArgument($"{name}: {count} images are more than {MaxImages} in one call.");
        }

        if (images == null)
        {
            throw NativeApiException.InvalidArgument($"{name} is NULL.");
        }

        uint stride = *(uint*)images;
        var result = new RgbImage[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = NativeImages.Read((byte*)images + ((long)i * stride), $"{name}[{i}]");
        }

        return result;
    }

    /// <summary>Reads the control conditions; a condition without an image takes the request's <paramref name="image"/>.</summary>
    private static ControlCondition[]? ReadControls(NativeImageControl* controls, nuint count, RgbImage? image)
    {
        if (count == 0)
        {
            return null;
        }

        if (count > MaxImages)
        {
            throw NativeApiException.InvalidArgument($"options.control_count {count} is more than {MaxImages}.");
        }

        if (controls == null)
        {
            throw NativeApiException.InvalidArgument("options.controls is NULL but control_count is not 0.");
        }

        uint stride = controls->StructSize;
        var result = new ControlCondition[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            string name = $"options.controls[{i}]";
            var read = ReadSized<NativeImageControl>((byte*)controls + ((long)i * stride), stride, name);
            if (read.Encoding > (uint)ControlImageEncoding.HalfByteRange)
            {
                throw NativeApiException.InvalidArgument($"{name}.encoding {read.Encoding} is not a SHARPLIGHT_CONTROL_ENCODING_* value.");
            }

            CheckNotNegative(read.Mode, $"{name}.mode");
            CheckScale(read.Scale, $"{name}.scale");
            CheckFraction(read.Start, $"{name}.start");
            CheckFraction(read.End, $"{name}.end");
            var condition = read.Image != null
                ? NativeImages.Read(read.Image, $"{name}.image")
                : image ?? throw NativeApiException.InvalidArgument($"{name}.image is NULL and there is no options.image to take instead.");
            result[i] = new ControlCondition(condition)
            {
                Scale = read.Scale > 0 ? read.Scale : null,
                Mode = read.Mode > 0 ? read.Mode - 1 : null,
                Start = read.Start > 0 ? read.Start : null,
                End = read.End > 0 ? read.End : null,
                Encoding = read.Encoding > 0 ? (ControlImageEncoding)read.Encoding : null,
            };
        }

        return result;
    }

    /// <summary>Reads the views of a 3D generation (NULL / 0 = none).</summary>
    private static MeshGenerationView[] ReadViews(void* views, nuint count)
    {
        if (count == 0)
        {
            return [];
        }

        if (count > MaxImages)
        {
            throw NativeApiException.InvalidArgument($"view_count {count} is more than {MaxImages}.");
        }

        if (views == null)
        {
            throw NativeApiException.InvalidArgument("views is NULL but view_count is not 0.");
        }

        uint stride = *(uint*)views;
        var result = new MeshGenerationView[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            string name = $"views[{i}]";
            var read = ReadSized<NativeMeshView>((byte*)views + ((long)i * stride), stride, name);
            var side = read.Side switch
            {
                0 => (ObjectSide?)null,
                1 => ObjectSide.Front,
                2 => ObjectSide.Left,
                3 => ObjectSide.Back,
                4 => ObjectSide.Right,
                _ => throw NativeApiException.InvalidArgument($"{name}.side {read.Side} is not a SHARPLIGHT_SIDE_* value."),
            };
            var image = NativeImages.Read(read.Image, $"{name}.image");
            ReadOnlyMemory<byte> alpha = read.Foreground != null
                ? Alpha(read.Foreground, $"{name}.foreground", requireAlpha: false)
                : read.Image->Format is NativeImages.Rgba8 or NativeImages.Bgra8 ? Alpha(read.Image, $"{name}.image", requireAlpha: true) : default;
            if (!alpha.IsEmpty && alpha.Length != image.Width * image.Height)
            {
                throw NativeApiException.InvalidArgument($"{name}.foreground is not the size of {name}.image ({image.Width} x {image.Height}).");
            }

            result[i] = new MeshGenerationView(image, alpha, side);
        }

        return result;
    }

    /// <summary>
    /// The coverage channel of a mask image: GRAY8 itself, the alpha of RGBA8 / BGRA8 (and with <paramref name="requireAlpha"/> false the first
    /// channel of RGB8).
    /// </summary>
    private static byte[] Alpha(NativeImage* image, string name, bool requireAlpha)
    {
        // Checks the struct, the size and the format.
        var checkedImage = NativeImages.Read(image, name);
        int format = image->Format;
        if (format == NativeImages.Rgb8 && requireAlpha)
        {
            return [];
        }

        int bytesPerPixel = NativeImages.BytesPerPixel(format);
        int channel = format switch
        {
            NativeImages.Rgba8 or NativeImages.Bgra8 => 3,
            _ => 0,
        };
        int stride = image->Stride == 0 ? checkedImage.Width * bytesPerPixel : image->Stride;
        var alpha = new byte[checkedImage.Width * checkedImage.Height];
        for (int y = 0; y < checkedImage.Height; y++)
        {
            var row = image->Pixels + ((long)y * stride);
            for (int x = 0; x < checkedImage.Width; x++)
            {
                alpha[(y * checkedImage.Width) + x] = row[(x * bytesPerPixel) + channel];
            }
        }

        return alpha;
    }

    /// <summary>A pair of on / off flags as an optional switch; both is an error.</summary>
    private static bool? Toggle(uint flags, uint on, uint off, string name)
    {
        bool setOn = (flags & on) != 0;
        bool setOff = (flags & off) != 0;
        if (setOn && setOff)
        {
            throw NativeApiException.InvalidArgument($"options.flags has both {name} and its opposite.");
        }

        return setOn ? true : setOff ? false : null;
    }

    private static void CheckSize(int width, int height)
    {
        if (width is < 0 or > NativeImages.MaxSide || height is < 0 or > NativeImages.MaxSide)
        {
            throw NativeApiException.InvalidArgument($"options.width {width} / height {height} is not between 0 and {NativeImages.MaxSide} (0 = the default).");
        }
    }

    private static void CheckNotNegative(int value, string name)
    {
        if (value < 0)
        {
            throw NativeApiException.InvalidArgument($"{name} {value} is negative.");
        }
    }

    private static void CheckScale(float value, string name)
    {
        if (!float.IsFinite(value) || value < 0)
        {
            throw NativeApiException.InvalidArgument($"{name} {value} is negative or not finite.");
        }
    }

    private static void CheckFraction(float value, string name)
    {
        if (!(value is >= 0f and <= 1f))
        {
            throw NativeApiException.InvalidArgument($"{name} {value} is not between 0 and 1.");
        }
    }

    private static void CheckRate(double value)
    {
        if (!double.IsFinite(value) || value < 0 || value > 1000)
        {
            throw NativeApiException.InvalidArgument($"options.frames_per_second {value} is not between 0 and 1000 (0 = the default).");
        }
    }
}
