using Sharplight.ImageGeneration;
using Sharplight.ThreeD;
using Sharplight.Video;
using Sharplight.VideoEnhancement;
using Sharplight.VideoGeneration;

namespace Sharplight.Native;

/// <summary>Writes the result and info structs of the generation functions (#1488), each in one allocation (<see cref="NativeBlock"/>).</summary>
internal static unsafe class NativeGenerationResults
{
    /// <summary><c>SHARPLIGHT_COLOR_CORRECTION_*</c> of a <see cref="VideoColorCorrection"/>.</summary>
    public static int ColorCorrection(VideoColorCorrection value) => value switch
    {
        VideoColorCorrection.None => 1,
        VideoColorCorrection.Wavelet => 2,
        VideoColorCorrection.AdaIn => 3,
        _ => 0,
    };

    /// <summary>A <c>sharplight_image_generation_result</c>.</summary>
    public static NativeImageGenerationResult* Images(ImageGenerationResult generated, TimeSpan total, NativeOutput output)
    {
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeImageGenerationResult>(1);
        int entries = block.Reserve<NativeImage>(generated.Images.Count);
        var pixels = generated.Images.Select(image => NativeImages.Reserve(block, image)).ToArray();
        block.Allocate();
        var images = block.At<NativeImage>(entries);
        for (int i = 0; i < pixels.Length; i++)
        {
            images[i] = NativeImages.Put(block, pixels[i], generated.Images[i]);
        }

        var result = block.At<NativeImageGenerationResult>(header);
        *result = new NativeImageGenerationResult
        {
            StructSize = (uint)sizeof(NativeImageGenerationResult),
            ImageSize = (uint)sizeof(NativeImage),
            ImageCount = (nuint)pixels.Length,
            Seed = unchecked((ulong)generated.Seed),
            TotalMs = total.TotalMilliseconds,
            Images = images,
        };
        return result;
    }

    /// <summary>A <c>sharplight_video_result</c> (generated or enhanced).</summary>
    public static NativeVideoResult* Video(VideoClip clip, long seed, TimeSpan total, NativeOutput output)
    {
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeVideoResult>(1);
        int entries = block.Reserve<NativeImage>(clip.Frames.Count);
        var pixels = clip.Frames.Select(frame => NativeImages.Reserve(block, frame)).ToArray();
        var audio = clip.Audio;
        int samples = block.ReserveOutput<float>(audio?.Samples.Length ?? 0);
        block.Allocate();
        var frames = block.At<NativeImage>(entries);
        for (int i = 0; i < pixels.Length; i++)
        {
            frames[i] = NativeImages.Put(block, pixels[i], clip.Frames[i]);
        }

        var sound = block.At<float>(samples);
        if (audio is not null && sound != null)
        {
            audio.Samples.Span.CopyTo(new Span<float>(sound, audio.Samples.Length));
        }

        var result = block.At<NativeVideoResult>(header);
        *result = new NativeVideoResult
        {
            StructSize = (uint)sizeof(NativeVideoResult),
            FrameSize = (uint)sizeof(NativeImage),
            FrameCount = (nuint)pixels.Length,
            FramesPerSecond = clip.FramesPerSecond,
            Seed = unchecked((ulong)seed),
            TotalMs = total.TotalMilliseconds,
            Frames = frames,
            AudioSamples = sound,
            AudioFrames = sound == null ? 0 : (nuint)audio!.FrameCount,
            AudioSampleRate = sound == null ? 0 : (uint)audio!.SampleRate,
            AudioChannels = sound == null ? 0 : (uint)audio!.Channels,
        };
        return result;
    }

    /// <summary>A <c>sharplight_mesh_result</c>, with the mesh as binary glTF when <paramref name="glb"/>.</summary>
    public static NativeMeshResult* Mesh(Mesh3D mesh, long seed, bool glb, TimeSpan total, NativeOutput output)
    {
        // The GLB is laid out first (its size is known before it is written) and then written straight into the result or the host's memory
        // (#1531: no MemoryStream, no intermediate arrays).
        var file = glb ? MeshFiles.GlbLayout.Of(mesh) : null;
        int glbSize = file?.Size ?? 0;
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeMeshResult>(1);
        int positions = block.ReserveOutput<float>(mesh.Positions.Length);
        int normals = block.ReserveOutput<float>(mesh.Normals.Length);
        int indices = block.ReserveOutput<int>(mesh.Indices.Length);
        int colors = block.ReserveOutput<byte>(mesh.Colors.Length);
        int glbBytes = block.ReserveOutput<byte>(glbSize);
        block.Allocate();
        Copy(mesh.Positions.Span, block.At<float>(positions));
        Copy(mesh.Normals.Span, block.At<float>(normals));
        Copy(mesh.Indices.Span, block.At<int>(indices));
        Copy(mesh.Colors.Span, block.At<byte>(colors));
        file?.Write(new Span<byte>(block.At<byte>(glbBytes), glbSize));
        var result = block.At<NativeMeshResult>(header);
        *result = new NativeMeshResult
        {
            StructSize = (uint)sizeof(NativeMeshResult),
            Flags = mesh.Kind == MeshOutputKind.PointCloud ? Exports.MeshPointCloud : 0,
            VertexCount = (nuint)mesh.VertexCount,
            TriangleCount = (nuint)mesh.TriangleCount,
            Seed = unchecked((ulong)seed),
            TotalMs = total.TotalMilliseconds,
            Positions = block.At<float>(positions),
            Normals = block.At<float>(normals),
            Colors = block.At<byte>(colors),
            Indices = block.At<int>(indices),
            Glb = block.At<byte>(glbBytes),
            GlbSize = (nuint)glbSize,
        };
        return result;
    }

    /// <summary>A <c>sharplight_image_generation_info</c>.</summary>
    public static NativeImageGenerationInfo* Info(IImageGenerator generator)
    {
        var d = generator.Defaults;
        var c = generator.Capabilities;
        var block = new NativeBlock();
        int header = block.Reserve<NativeImageGenerationInfo>(1);
        int modes = block.Reserve<int>(c.ControlModes.Count);
        int sampler = block.Reserve(d.Sampler);
        block.Allocate();
        Copy(c.ControlModes.ToArray(), block.At<int>(modes));
        var info = block.At<NativeImageGenerationInfo>(header);
        *info = new NativeImageGenerationInfo
        {
            StructSize = (uint)sizeof(NativeImageGenerationInfo),
            Flags = (c.SupportsClassifierFreeGuidance ? Exports.ImageGenerationGuidance : 0)
                | (c.SupportsImageGuidance ? Exports.ImageGenerationImageGuidance : 0)
                | (c.SupportsAestheticScore ? Exports.ImageGenerationAestheticScore : 0)
                | (c.SupportsTinyAutoencoder ? Exports.ImageGenerationTinyAutoencoder : 0)
                | (c.SupportsControl ? Exports.ImageGenerationControl : 0)
                | (c.SupportsInpaintingControl ? Exports.ImageGenerationInpaintingControl : 0)
                | (c.SupportsControlImageEncoding ? Exports.ImageGenerationControlEncoding : 0),
            Width = d.Width,
            Height = d.Height,
            Steps = d.Steps,
            GuidanceScale = d.GuidanceScale,
            ImageGuidanceScale = d.ImageGuidanceScale,
            AestheticScore = d.AestheticScore,
            MaxReferenceImages = c.MaxReferenceImages,
            ControlNets = c.ControlNets,
            Sampler = block.Put(sampler, d.Sampler),
            ControlModeCount = (nuint)c.ControlModes.Count,
            ControlModes = block.At<int>(modes),
            SizeMultiple = c.SizeMultiple,
        };
        return info;
    }

    /// <summary>A <c>sharplight_video_generation_info</c>.</summary>
    public static NativeVideoGenerationInfo* Info(IVideoGenerator generator)
    {
        var d = generator.Defaults;
        var c = generator.Capabilities;
        var block = new NativeBlock();
        int header = block.Reserve<NativeVideoGenerationInfo>(1);
        int sampler = block.Reserve(d.Sampler);
        int negative = block.Reserve(d.NegativePrompt);
        block.Allocate();
        var info = block.At<NativeVideoGenerationInfo>(header);
        *info = new NativeVideoGenerationInfo
        {
            StructSize = (uint)sizeof(NativeVideoGenerationInfo),
            Flags = (c.SupportsImage ? Exports.VideoGenerationImage : 0)
                | (c.RequiresImage ? Exports.VideoGenerationRequiresImage : 0)
                | (c.SupportsLastImage ? Exports.VideoGenerationLastImage : 0)
                | (d.DynamicGuidance ? Exports.VideoGenerationDynamicGuidance : 0),
            Width = d.Width,
            Height = d.Height,
            Frames = d.Frames,
            Steps = d.Steps,
            FramesPerSecond = d.FramesPerSecond,
            GuidanceScale = d.GuidanceScale,
            SizeMultiple = c.SizeMultiple,
            FrameStep = c.FrameStep,
            Sampler = block.Put(sampler, d.Sampler),
            NegativePrompt = block.Put(negative, d.NegativePrompt),
        };
        return info;
    }

    /// <summary>A <c>sharplight_video_enhancement_info</c>.</summary>
    public static NativeVideoEnhancementInfo* Info(IVideoEnhancer enhancer)
    {
        var d = enhancer.Defaults;
        var c = enhancer.Capabilities;
        var block = new NativeBlock();
        int header = block.Reserve<NativeVideoEnhancementInfo>(1);
        block.Allocate();
        var info = block.At<NativeVideoEnhancementInfo>(header);
        *info = new NativeVideoEnhancementInfo
        {
            StructSize = (uint)sizeof(NativeVideoEnhancementInfo),
            ColorCorrection = ColorCorrection(d.ColorCorrection),
            Scale = d.Scale,
            FramesPerBatch = d.FramesPerBatch,
            SizeMultiple = c.SizeMultiple,
            FrameMultiple = c.FrameMultiple,
        };
        return info;
    }

    /// <summary>A <c>sharplight_mesh_generation_info</c>.</summary>
    public static NativeMeshGenerationInfo* Info(IMeshGenerator generator)
    {
        var d = generator.Defaults;
        var c = generator.Capabilities;
        var block = new NativeBlock();
        int header = block.Reserve<NativeMeshGenerationInfo>(1);
        block.Allocate();
        var info = block.At<NativeMeshGenerationInfo>(header);
        *info = new NativeMeshGenerationInfo
        {
            StructSize = (uint)sizeof(NativeMeshGenerationInfo),
            Flags = (c.Output == MeshOutputKind.PointCloud ? Exports.MeshPointCloud : 0)
                | (c.SupportsImage ? Exports.MeshImage : 0)
                | (c.SupportsPrompt ? Exports.MeshPrompt : 0)
                | (c.SupportsColors ? Exports.MeshColors : 0)
                | (c.SupportsDenoising ? Exports.MeshDiffusion : 0),
            MaxImages = c.MaxImages,
            Steps = d.Steps ?? 0,
            GuidanceScale = d.GuidanceScale ?? 0f,
            Resolution = d.Resolution ?? 0,
        };
        return info;
    }

    private static void Copy<T>(ReadOnlySpan<T> values, T* target)
        where T : unmanaged
    {
        if (target != null)
        {
            values.CopyTo(new Span<T>(target, values.Length));
        }
    }
}
