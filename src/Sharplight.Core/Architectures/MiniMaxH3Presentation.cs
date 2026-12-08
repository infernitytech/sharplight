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
/// begin and end tokens included, are tagged as video for the denoiser. Reference videos (a timestamped vision block per pair of frames
/// sampled at 2 per second) are not presented yet.
/// </summary>
internal static class MiniMaxH3Presentation
{
    private const string VisionStart = "<|vision_start|>";
    private const string VisionEnd = "<|vision_end|>";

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
            if (references.Any(r => r.Picture is not null))
            {
                throw new NotSupportedException("MiniMax H3's text encoder has no vision tower: keyframes and reference pictures cannot be presented to it.");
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

    private static string AudioLabel(int ordinal) => string.Create(CultureInfo.InvariantCulture, $"<Audio {ordinal}>: ");
}
