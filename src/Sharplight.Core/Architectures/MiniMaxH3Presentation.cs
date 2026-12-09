using System.Globalization;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// MiniMax H3's presentation of a request to its Qwen3-VL text encoder (diffusers 0.43 <c>modular_pipelines/minimax_h3/encoders.py</c>):
/// every keyframe (first / last frame checkpoint) or reference (reference checkpoint) in request order prepends its label —
/// <c>"&lt;Audio j&gt;: "</c> for a reference with sound, then <c>"&lt;Picture i&gt;: "</c> and a vision block
/// (<c>&lt;|vision_start|&gt;</c>, one row per merged patch of the picture, <c>&lt;|vision_end|&gt;</c>) for a picture, numbered per
/// modality — and the prompt follows verbatim; no chat template, no special tokens. The pictures go through the encoder's vision tower
/// (<see cref="WellKnown.VisionEncodeGraph"/>: Qwen3-VL's image processor, the tower, its DeepStack mergers) and their rows take M-RoPE
/// positions as transformers' Qwen3-VL <c>get_rope_index</c> lays them out (<see cref="Qwen35Multimodal"/>). A vision block's rows,
/// begin and end tokens included, are tagged as video for the denoiser. A reference video is labelled <c>"&lt;Video k&gt;: "</c> (after its
/// <c>"&lt;Audio j&gt;: "</c> when it has sound) and followed by one vision block per pair of its frames sampled at 2 per second
/// (<see cref="SampleVideo"/>), each after its timestamp <c>"&lt;t seconds&gt;"</c>: the pairs go through Qwen3-VL's video processor
/// (<see cref="VisionPreprocessor.ProcessQwen3VideoFrames"/>) and the tower, their rows take <c>&lt;|video_pad|&gt;</c>'s place, and
/// every block is laid out like a picture (transformers' <c>get_rope_index</c> splits a video's grid into single-pair grids).
/// </summary>
internal static class MiniMaxH3Presentation
{
    private const string VisionStart = "<|vision_start|>";
    private const string VisionEnd = "<|vision_end|>";

    /// <summary>The rate MiniMax H3 reads a reference video at (diffusers' <c>video_sample_fps</c>).</summary>
    public const double VideoSampleFps = 2.0;

    // Qwen3-VL's video processor (video_preprocessor_config.json of every Qwen3-VL release): size.shortest_edge / longest_edge, the
    // bounds of all frames' pixels together.
    private const long VideoMinPixels = 4_096;
    private const long VideoMaxPixels = 25_165_824;

    /// <summary>
    /// Wraps the compiled vision tower of a MiniMax H3 model (component <see cref="ModelComponentRoles.TextEncoder"/>, graph
    /// <see cref="WellKnown.VisionEncodeGraph"/>) with Qwen3-VL's image processor; a picture is resized to at most the processor's
    /// largest image (16,777,216 pixels).
    /// </summary>
    /// <param name="model">The built model.</param>
    /// <param name="tower">The compiled tower graph.</param>
    /// <exception cref="NotSupportedException">The model's text encoder has no vision tower.</exception>
    public static VisionEncoder CreateEncoder(ModelDefinition model, CompiledModel tower)
    {
        var vision = VisionParameters.Of(model) ?? throw new NotSupportedException("MiniMax H3's text encoder has no vision tower: pictures cannot be presented.");
        long unit = (long)vision.PatchSize * vision.SpatialMergeSize * vision.PatchSize * vision.SpatialMergeSize;
        int maxTokens = (int)Math.Max(1, vision.MaxPixels / unit);
        return VisionEncoder.FromCompiled(model, tower, maxTokens, new Qwen35Multimodal());
    }

    /// <summary>
    /// The symbol bounds to compile the vision tower with for a request's keyframes, reference pictures and video frames (#2341: GPU
    /// providers size the tower's activations by them; without bounds the compile fails): the merged tokens of the largest picture or
    /// frame, from its size in units of the merged patch (<c>patch · merge</c> pixels per side, plus one unit for the processor's rounding),
    /// at least 4× the processor's smallest image (small pictures are enlarged to it) and at most its largest image.
    /// </summary>
    /// <param name="model">The built model (its <c>vision.*</c> properties describe the tower).</param>
    /// <param name="references">The keyframes / references of the request.</param>
    /// <exception cref="NotSupportedException">The model's text encoder has no vision tower.</exception>
    public static Dictionary<string, long> TowerBounds(ModelDefinition model, IEnumerable<MiniMaxH3PresentedReference> references)
    {
        ArgumentNullException.ThrowIfNull(references);
        var vision = VisionParameters.Of(model) ?? throw new NotSupportedException("MiniMax H3's text encoder has no vision tower: pictures cannot be presented.");
        long side = (long)vision.PatchSize * vision.SpatialMergeSize;
        long maxTokens = Math.Max(1, vision.MaxPixels / (side * side));
        long tokens = 4 * Math.Max(1, vision.MinPixels / (side * side));
        foreach (var reference in references)
        {
            var (width, height) = reference.Picture is { } picture ? (picture.Width, picture.Height)
                : reference.Video is { } video ? (video.Width, video.Height)
                : (0, 0);
            if (width > 0)
            {
                tokens = Math.Max(tokens, ((width + side - 1) / side + 1) * ((height + side - 1) / side + 1));
            }
        }

        tokens = vision.PaddedTokenBound((int)Math.Min(tokens, maxTokens));
        long patches = tokens * vision.MergeUnit;
        // As VisionEncoder bounds a compiled tower: patches, merged tokens, output rows with separators, class rows, ViT windows.
        return new Dictionary<string, long>
        {
            [VisionParameters.PatchSymbol] = patches,
            [VisionParameters.MergedSymbol] = tokens,
            [VisionParameters.OutputSymbol] = 2 * tokens + 2,
            [VisionParameters.TrunkSymbol] = patches + tokens,
            [VisionParameters.VitMergedSymbol] = patches / 4,
        };
    }

    /// <summary>The rows of a presentation (see the class remarks).</summary>
    /// <param name="model">The built model (its <c>vision.*</c> properties describe the tower).</param>
    /// <param name="tokenizer">The model's tokenizer (the embedded Qwen3-VL vocabulary).</param>
    /// <param name="prompt">The prompt.</param>
    /// <param name="references">The keyframes or references in request order (none: the prompt alone).</param>
    /// <param name="encoder">The vision tower (<see cref="CreateEncoder"/>); needed only when a reference has a picture.</param>
    /// <exception cref="NotSupportedException">A picture is given but the text encoder has no vision tower or no encoder was given.</exception>
    public static MiniMaxH3PresentationRows Build(ModelDefinition model, ITokenizer tokenizer, string prompt, IReadOnlyList<MiniMaxH3PresentedReference> references,
        VisionEncoder? encoder)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(references);
        var vision = VisionParameters.Of(model);
        int? Lookup(string text)
        {
            var ids = tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
            return ids.Length == 1 ? ids[0] : null;
        }

        int[] Text(string text) => tokenizer.Encode(text, addSpecial: false, parseSpecial: false);
        if (vision is null)
        {
            if (references.Any(r => r.Picture is not null || r.Video is not null))
            {
                throw new NotSupportedException("MiniMax H3's text encoder has no vision tower: keyframes, reference pictures and videos cannot be presented to it.");
            }

            int[] textOnly = [.. references.Where(r => r.HasAudio).SelectMany((_, j) => Text(AudioLabel(j + 1))), .. Text(prompt)];
            return new MiniMaxH3PresentationRows { Tokens = textOnly, Tags = Enumerable.Repeat(MiniMaxH3Layout.TextTag, textOnly.Length).ToArray() };
        }

        var context = new MultimodalContext(model, Lookup);
        int start = context.RequireToken(VisionStart);
        int end = context.RequireToken(VisionEnd);
        int pad = context.RequireToken(vision.ImageToken);
        var tokens = new List<int>();
        var pictures = new List<PreprocessedImage>();
        var embeddings = new List<float[]>();
        int audio = 0;
        int videos = 0;
        foreach (var reference in references)
        {
            if (reference.HasAudio)
            {
                tokens.AddRange(Text(AudioLabel(++audio)));
            }

            if (reference.Picture is { } picture)
            {
                if (encoder is null)
                {
                    throw new NotSupportedException("Presenting a picture to MiniMax H3's text encoder needs its vision tower (MiniMaxH3Presentation.CreateEncoder).");
                }

                var preprocessed = encoder.Preprocess(picture);
                pictures.Add(preprocessed);
                embeddings.Add(encoder.EncodeToArray(preprocessed));
                tokens.AddRange(Text(string.Create(CultureInfo.InvariantCulture, $"<Picture {pictures.Count}>: ")));
                tokens.AddRange([start, pad, end]);
            }

            if (reference.Video is { } video)
            {
                if (encoder is null)
                {
                    throw new NotSupportedException("Presenting a video to MiniMax H3's text encoder needs its vision tower (MiniMaxH3Presentation.CreateEncoder).");
                }

                var (frames, timestamps) = SampleVideo(video.Frames, video.FramesPerSecond, VideoSampleFps, vision.TemporalPatchSize);
                var blocks = encoder.Preprocessor.ProcessQwen3VideoFrames(frames, VideoMinPixels, VideoMaxPixels);
                if (blocks.Count != timestamps.Length)
                {
                    throw new InvalidOperationException($"A reference video was merged into {blocks.Count} vision blocks for {timestamps.Length} timestamps.");
                }

                tokens.AddRange(Text(string.Create(CultureInfo.InvariantCulture, $"<Video {++videos}>: ")));
                for (int b = 0; b < blocks.Count; b++)
                {
                    pictures.Add(blocks[b]);
                    embeddings.Add(encoder.EncodeToArray(blocks[b]));
                    tokens.AddRange(Text($"<{FormatTenths(timestamps[b])} seconds>"));
                    tokens.AddRange([start, pad, end]);
                }
            }
        }

        tokens.AddRange(Text(prompt));
        var assembled = new Qwen35Multimodal().Assemble(context, [.. tokens], pictures, 0);
        int rows = assembled.Length;
        int width = vision.EmbeddingWidth;
        var rowEmbeddings = new float[(long)rows * width];
        var mask = new float[rows];
        var tags = new int[rows];
        for (int row = 0; row < rows; row++)
        {
            int image = assembled.ImageIndex[row];
            bool visionRow = image >= 0 || assembled.Tokens[row] == start || assembled.Tokens[row] == end;
            tags[row] = visionRow ? MiniMaxH3Layout.VideoTag : MiniMaxH3Layout.TextTag;
            if (image >= 0)
            {
                embeddings[image].AsSpan(assembled.ImageRow[row] * width, width).CopyTo(rowEmbeddings.AsSpan(row * width));
                mask[row] = 1f;
            }
        }

        return new MiniMaxH3PresentationRows
        {
            Tokens = assembled.Tokens,
            Tags = tags,
            Positions = assembled.Positions,
            PositionAxes = assembled.PositionAxes,
            Embeddings = rowEmbeddings,
            EmbeddingWidth = width,
            Mask = mask,
        };
    }

    /// <summary>
    /// The frames MiniMax H3 reads from a reference video and the timestamp of every vision block (diffusers'
    /// <c>_sample_video_condition_frames</c>): every (<paramref name="fps"/> / <paramref name="sampleFps"/>)-th frame (Python's round of a float
    /// cursor, duplicates dropped); the n-th sampled frame is at n / <paramref name="sampleFps"/> seconds, the last timestamp repeated to a
    /// multiple of <paramref name="temporalPatch"/>, and a block's timestamp is the mean of its group's first and last.
    /// </summary>
    /// <param name="frames">The normalized reference video's frames.</param>
    /// <param name="fps">Their rate (MiniMax H3's 24).</param>
    /// <param name="sampleFps">The rate the encoder reads at (<see cref="VideoSampleFps"/>).</param>
    /// <param name="temporalPatch">Qwen3-VL's temporal patch (2).</param>
    /// <exception cref="ArgumentException">The video is too short for one group of <paramref name="temporalPatch"/> sampled frames.</exception>
    internal static (IReadOnlyList<RgbImage> Frames, double[] Timestamps) SampleVideo(IReadOnlyList<RgbImage> frames, double fps, double sampleFps, int temporalPatch)
    {
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fps);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleFps);
        temporalPatch = Math.Max(1, temporalPatch);
        double stride = fps / sampleFps;
        var indices = new List<int>();
        double cursor = 0;
        // Python's round(): half to even.
        while (Math.Round(cursor, MidpointRounding.ToEven) < frames.Count)
        {
            int index = (int)Math.Round(cursor, MidpointRounding.ToEven);
            if (indices.Count == 0 || index > indices[^1])
            {
                indices.Add(index);
            }

            cursor += stride;
        }

        if (indices.Count < temporalPatch)
        {
            int minimum = (int)Math.Round((temporalPatch - 1) * stride, MidpointRounding.ToEven) + 1;
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"A reference video is read at {sampleFps:G} fps and its sampled frames are merged in groups of {temporalPatch}, so it must run at least {minimum} frames at {fps:G} fps, got {frames.Count}."),
                nameof(frames));
        }

        var times = indices.Select((_, n) => n / sampleFps).ToList();
        while (times.Count % temporalPatch != 0)
        {
            times.Add(times[^1]);
        }

        var blocks = new double[times.Count / temporalPatch];
        for (int b = 0; b < blocks.Length; b++)
        {
            blocks[b] = (times[b * temporalPatch] + times[(b * temporalPatch) + temporalPatch - 1]) / 2;
        }

        return (indices.Select(i => frames[i]).ToArray(), blocks);
    }

    /// <summary>
    /// Python's <c>f"{value:.1f}"</c>: the exact binary value rounded to tenths, a tie to even (0.25 → "0.2", 0.75 → "0.8"), as
    /// diffusers renders a block's timestamp.
    /// </summary>
    /// <param name="value">A finite value.</param>
    internal static string FormatTenths(double value)
    {
        if (!double.IsFinite(value))
        {
            throw new ArgumentOutOfRangeException(nameof(value), value, "The timestamp must be finite.");
        }

        bool negative = double.IsNegative(value);
        long bits = BitConverter.DoubleToInt64Bits(Math.Abs(value));
        int exponent = (int)((bits >> 52) & 0x7FF);
        long mantissa = bits & 0xF_FFFF_FFFF_FFFFL;
        if (exponent == 0)
        {
            exponent = 1;
        }
        else
        {
            mantissa |= 1L << 52;
        }

        // |value| = mantissa · 2^(exponent − 1075); tenths = round_half_even(|value| · 10), exactly.
        int shift = exponent - 1075;
        System.Numerics.BigInteger scaled = new System.Numerics.BigInteger(mantissa) * 10;
        System.Numerics.BigInteger tenths;
        if (shift >= 0)
        {
            tenths = scaled << shift;
        }
        else
        {
            var denominator = System.Numerics.BigInteger.One << -shift;
            tenths = System.Numerics.BigInteger.DivRem(scaled, denominator, out var remainder);
            int half = (remainder * 2).CompareTo(denominator);
            if (half > 0 || (half == 0 && !tenths.IsEven))
            {
                tenths += 1;
            }
        }

        var whole = System.Numerics.BigInteger.DivRem(tenths, 10, out var fraction);
        return string.Create(CultureInfo.InvariantCulture, $"{(negative ? "-" : "")}{whole}.{fraction}");
    }

    private static string AudioLabel(int ordinal) => string.Create(CultureInfo.InvariantCulture, $"<Audio {ordinal}>: ");
}
