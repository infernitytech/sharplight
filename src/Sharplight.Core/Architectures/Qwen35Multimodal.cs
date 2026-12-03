using System.Globalization;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Image prompt assembly of the Qwen3.5 family (canonical arch <c>qwen3_5</c>). The chat template wraps an image as
/// <c>&lt;|vision_start|&gt;&lt;|image_pad|&gt;&lt;|vision_end|&gt;</c>; each <c>&lt;|image_pad|&gt;</c> placeholder expands to one
/// row per merged image patch whose embeddings come from the vision encoder. M-RoPE positions (axes: time, row, column,
/// unused): an image whose output grid is ny × nx starting at position p gives its row r, column c the positions
/// (p, p + r, p + c, 0); the text after the image continues at p + max(nx, ny) (a separator after every row, Hunyuan v4 Flash's newline column, is
/// column nx, so the grid is nx + 1 wide). Text tokens use the same position on the
/// first three axes. The same layout serves the generic <c>decoder</c> with a vision tower (Qwen2-VL, Qwen2.5-VL, Qwen3-VL and PaddleOCR-VL,
/// whose M-RoPE image positions are those of Qwen3.5; the placeholder is the tower's <see cref="VisionParameters.ImageToken"/>, PaddleOCR-VL's
/// <c>&lt;|IMAGE_PLACEHOLDER|&gt;</c>); DeepStack blocks travel in the image rows' embeddings. Towers with sequential image positions
/// (<see cref="VisionParameters.SequentialImagePositions"/>, HunyuanVL's XD-RoPE) lay an image out as its encoder rows (begin, grid rows each followed
/// by a separator, end): every row takes the next position on the first axis, a grid row (column, row, image ordinal) on the other three, the
/// begin and end rows their position on every axis; text tokens carry their position on all four axes. Towers with grouped image positions
/// (<see cref="VisionParameters.GroupedImagePositions"/>, CogVLM) give the begin row, all grid rows together and the end row one position each;
/// a language model without M-RoPE has a single position axis. With <see cref="VisionParameters.AllButLastMediaWeightRows"/> the prompt marks
/// which image rows use the language model's media weight set (<see cref="MultimodalPrompt.MediaWeights"/>).
/// <c>&lt;|IMAGE_PLACEHOLDER|&gt;</c>); DeepStack blocks travel in the image rows' embeddings. A model with one position axis (DeepSeek-OCR, whose
/// placeholder is <c>&lt;image&gt;</c>) gets consecutive positions for all rows instead, unless its tower has grouped image positions.
/// The layer-stack <c>hybrid</c> language models with a tower (LFM2-VL) <c>block_residual_decoder</c> (Inkling 2) and <c>latent_decoder</c> (Kimi-VL, K2.5, K3.1) have one position axis as well;
/// the <c>latent_decoder</c> of Hunyuan v4 Flash has M-RoPE (its rows as Qwen3.5's, the newline column included). MiniCPM-V 4.6 (<see cref="VisionParameters.MiniCpmVTileLayout"/>,
/// a Qwen3.5 language model) lays an image out as its processor does (image id, overview and slices framed by their tokens) and every row, text or
/// image, takes the next position on the three text axes; MiniCPM-V 4.7 (<see cref="VisionParameters.CanvasImagePositions"/>) has the same layout with
/// the image's rows on one canvas of M-RoPE positions (<see cref="MiniCpmVCanvasPositions"/>). PaliGemma (<see cref="VisionParameters.PrefixImageAttention"/>) puts the images first and
/// makes the whole prompt one bidirectional block.
/// </summary>
internal sealed class Qwen35Multimodal : IMultimodalArchitecture
{
    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => ["qwen3_5", "decoder", "hybrid", "block_residual_decoder", "latent_decoder"];

    // Position axes of an M-RoPE language model.
    private const int MropeAxes = 4;

    /// <inheritdoc/>
    public MultimodalPrompt Assemble(MultimodalContext context, ReadOnlySpan<int> tokens, IReadOnlyList<PreprocessedImage> images, int startPosition)
        => Assemble(context, tokens, images, [], startPosition);

    /// <inheritdoc/>
    /// <remarks>
    /// Videos (M-RoPE towers with <see cref="VisionParameters.VideoToken"/>: Qwen2-VL, Qwen2.5-VL, Qwen2.5-Omni) lay out their slices' rows one after the other
    /// from the placeholder's position p, slice t's row (r, c) at (p + T(t), p + r, p + c) with the time position T(t) of
    /// <see cref="VisionParameters.VideoPositionsPerSecond"/>; text continues after the largest position. With an audio track (Qwen2.5-Omni's
    /// <c>use_audio_in_video</c>, transformers' <c>get_rope_index</c> and the processor's <c>replace_video_with_audio_token</c>) the placeholder becomes
    /// begin token + interleaved chunks + end token: the begin token shares the previous row's position (the template's <c>&lt;|vision_bos|&gt;</c>), the
    /// frames' rows and the audio rows (audio row k at p + k on every axis) are cut into chunks of <see cref="VisionParameters.VideoAudioChunkSeconds"/> ·
    /// positions per second by time position (transformers' <c>get_chunked_index</c>, which moves to the next chunk by one at most per row, so a slice can
    /// be split), alternating video chunk j, audio chunk j; the end token and the next row (the template's <c>&lt;|vision_eos|&gt;</c>) take the last
    /// chunk's largest position + 1.
    /// </remarks>
    public MultimodalPrompt Assemble(MultimodalContext context, ReadOnlySpan<int> tokens, IReadOnlyList<PreprocessedImage> images,
        IReadOnlyList<PreprocessedVideo> videos, int startPosition)
    {
        ArgumentNullException.ThrowIfNull(videos);
        var vision = VisionParameters.Of(context.Model);
        string imageToken = vision?.ImageToken ?? VisionParameters.DefaultImageToken;
        bool sequential = vision?.ImagePositions == VisionParameters.SequentialImagePositions;
        bool grouped = vision?.ImagePositions == VisionParameters.GroupedImagePositions;
        int axes = context.Model.Property(Models.WellKnown.PositionAxes, MropeAxes);
        int textAxes = Math.Min(axes, sequential || grouped ? axes : 3);
        bool[]? mediaWeights = null;
        int imagePad = context.RequireToken(imageToken);
        int placeholders = 0;
        foreach (var t in tokens)
        {
            if (t == imagePad)
            {
                placeholders++;
            }
        }

        if (placeholders != images.Count)
        {
            throw new ArgumentException($"The prompt has {placeholders} {imageToken} placeholder(s) but {images.Count} image(s) were given.");
        }

        int videoPad = -1;
        if (videos.Count > 0)
        {
            if (vision is not { TakesVideo: true } || sequential || grouped || axes < 3 || vision.TileLayout.Length > 0 || vision.RowSeparator
                || vision.ImageBoundary || vision.ImageAttention == VisionParameters.PrefixImageAttention)
            {
                throw new NotSupportedException("This model takes no video input.");
            }

            videoPad = context.RequireToken(vision.VideoToken);
            int videoPlaceholders = 0;
            foreach (var t in tokens)
            {
                if (t == videoPad)
                {
                    videoPlaceholders++;
                }
            }

            if (videoPlaceholders != videos.Count)
            {
                throw new ArgumentException($"The prompt has {videoPlaceholders} {vision.VideoToken} placeholder(s) but {videos.Count} video(s) were given.");
            }

            if (videos.Any(v => v.AudioRows > 0) && !vision.TakesAudioInVideo)
            {
                throw new NotSupportedException("This model takes no audio in video.");
            }
        }

        int rows = tokens.Length - placeholders - videos.Count;
        foreach (var im in images)
        {
            rows += im.TokenCount;
        }

        foreach (var v in videos)
        {
            rows += v.Rows + (v.AudioRows > 0 ? v.AudioRows + 2 : 0);
        }

        if (vision?.ImageAttention == VisionParameters.PrefixImageAttention)
        {
            return Prefix(tokens, images, imagePad, vision, context, startPosition, axes, textAxes);
        }

        // Grouped image positions (CogVLM) have their own layout on the single axis.
        if (!grouped && context.Model.Properties.TryGetValue(WellKnown.PositionAxes, out var axesValue) && Convert.ToInt32(axesValue, CultureInfo.InvariantCulture) == 1)
        {
            return Sequential(tokens, images, imagePad, vision, context, startPosition, 1, 1);
        }

        if (vision?.TileLayout == VisionParameters.MiniCpmVTileLayout)
        {
            // Text positions for the image rows too, on every text axis of the M-RoPE language model.
            return Sequential(tokens, images, imagePad, vision, context, startPosition, axes, textAxes);
        }

        var toks = new int[rows];
        var imageIndex = new int[rows];
        var imageRow = new int[rows];
        var pos = new int[rows * axes];
        if (vision?.MediaWeightRows == VisionParameters.AllButLastMediaWeightRows)
        {
            mediaWeights = new bool[rows];
        }

        int r = 0;
        int next = startPosition;
        int img = 0;
        int video = 0;
        int sliceIndex = images.Count;
        foreach (var t in tokens)
        {
            if (t == videoPad)
            {
                var v = videos[video++];
                (r, next) = LayOutVideo(vision!, context, v, sliceIndex, r, next, toks, imageIndex, imageRow, pos, axes);
                sliceIndex += v.Slices.Count;
                continue;
            }

            if (t != imagePad)
            {
                toks[r] = t;
                imageIndex[r] = -1;
                imageRow[r] = -1;
                for (int a = 0; a < textAxes; a++)
                {
                    pos[r * axes + a] = next;
                }

                next++;
                r++;
                continue;
            }
            var im = images[img];
            if (mediaWeights is not null)
            {
                mediaWeights.AsSpan(r, im.TokenCount - 1).Fill(true);
            }

            if (grouped)
            {
                for (int i = 0; i < im.TokenCount; i++, r++)
                {
                    imageIndex[r] = img;
                    imageRow[r] = i;
                    pos.AsSpan(r * axes, axes).Fill(next + GroupedOffset(vision!, im, i));
                }

                next += GroupedOffset(vision!, im, im.TokenCount - 1) + 1;
                img++;
                continue;
            }

            if (sequential)
            {
                for (int i = 0; i < im.TokenCount; i++, r++)
                {
                    imageIndex[r] = img;
                    imageRow[r] = i;
                    SequentialPosition(vision!, im, i, img, next + i, pos.AsSpan(r * axes, axes));
                }

                next += im.TokenCount;
                img++;
                continue;
            }

            // A separator after every grid row (Hunyuan v4 Flash's newline column) is one more column of the grid.
            int width = im.MergedWidth + (vision is { RowSeparator: true, RowSeparatorAfterLast: true, ImageBoundary: false } ? 1 : 0);
            for (int i = 0; i < im.TokenCount; i++, r++)
            {
                imageIndex[r] = img;
                imageRow[r] = i;
                pos[r * axes] = next;
                pos[r * axes + 1] = next + i / width;
                pos[r * axes + 2] = next + i % width;
            }
            next += Math.Max(width, im.MergedHeight);
            img++;
        }
        return new MultimodalPrompt
        {
            Tokens = toks, ImageIndex = imageIndex, ImageRow = imageRow, Positions = pos, PositionAxes = axes, NextPosition = next, MediaWeights = mediaWeights,
        };
    }

    /// <summary>
    /// Lays out a video's rows from row <paramref name="r"/> at position <paramref name="next"/> (see the remarks of <see cref="Assemble(MultimodalContext,
    /// ReadOnlySpan{int}, IReadOnlyList{PreprocessedImage}, IReadOnlyList{PreprocessedVideo}, int)"/>); returns the next row and position.
    /// </summary>
    private static (int Row, int Next) LayOutVideo(VisionParameters vision, MultimodalContext context, PreprocessedVideo video, int firstSlice, int r, int next,
        int[] toks, int[] imageIndex, int[] imageRow, int[] pos, int axes)
    {
        // The frames' rows: (slice, row in slice, time, height, width offsets from the first position).
        var frameRows = new List<(int Slice, int Row, int T, int H, int W)>(video.Rows);
        for (int s = 0; s < video.Slices.Count; s++)
        {
            var slice = video.Slices[s];
            int time = TimePosition(vision, s, video.SecondsPerSlice);
            for (int i = 0; i < slice.TokenCount; i++)
            {
                frameRows.Add((s, i, time, i / slice.MergedWidth, i % slice.MergedWidth));
            }
        }

        void Frame(int k, int start)
        {
            var f = frameRows[k];
            toks[r] = 0;
            imageIndex[r] = firstSlice + f.Slice;
            imageRow[r] = f.Row;
            pos[r * axes] = start + f.T;
            pos[r * axes + 1] = start + f.H;
            pos[r * axes + 2] = start + f.W;
            r++;
        }

        void Text(int token, int position)
        {
            toks[r] = token;
            imageIndex[r] = -1;
            imageRow[r] = -1;
            for (int a = 0; a < 3; a++)
            {
                pos[r * axes + a] = position;
            }

            r++;
        }

        if (video.AudioRows == 0)
        {
            int largest = 0;
            for (int k = 0; k < frameRows.Count; k++)
            {
                Frame(k, next);
                largest = Math.Max(largest, Math.Max(frameRows[k].T, Math.Max(frameRows[k].H, frameRows[k].W)));
            }

            return (r, next + largest + 1);
        }

        int begin = context.RequireToken(vision.VideoAudioBeginToken);
        int end = context.RequireToken(vision.VideoAudioEndToken);
        int audioRow = context.RequireToken(vision.VideoAudioRowToken);
        // The begin token shares the position of the row before (the template's vision begin token).
        int beginPosition = r > 0 ? next - 1 : next;
        Text(begin, beginPosition);
        int st = beginPosition + 1;
        int perChunk = (int)(vision.VideoPositionsPerSecond * vision.VideoAudioChunkSeconds);
        var videoChunks = ChunkedIndex(frameRows.Select(f => f.T).ToArray(), perChunk);
        var audioChunks = ChunkedIndex([.. Enumerable.Range(0, video.AudioRows)], perChunk);
        int lastLargest = st - 1;
        for (int j = 0; j < Math.Max(videoChunks.Count, audioChunks.Count); j++)
        {
            if (j < videoChunks.Count)
            {
                var (from, to) = videoChunks[j];
                lastLargest = int.MinValue;
                for (int k = from; k < to; k++)
                {
                    Frame(k, st);
                    lastLargest = Math.Max(lastLargest, st + Math.Max(frameRows[k].T, Math.Max(frameRows[k].H, frameRows[k].W)));
                }
            }

            if (j < audioChunks.Count)
            {
                var (from, to) = audioChunks[j];
                for (int k = from; k < to; k++)
                {
                    Text(audioRow, st + k);
                }

                lastLargest = st + to - 1;
            }
        }

        // The end token and the row after it (the template's vision end token) take the last chunk's largest position + 1.
        Text(end, lastLargest + 1);
        return (r, lastLargest + 1);
    }

    /// <summary>
    /// The M-RoPE time position of slice <paramref name="slice"/>: ⌊slice · seconds · positions per second⌋ in float32 (transformers' <c>.long()</c> of a
    /// float32 tensor), or the slice index without <see cref="VisionParameters.VideoPositionsPerSecond"/>.
    /// </summary>
    private static int TimePosition(VisionParameters vision, int slice, float secondsPerSlice)
    {
        if (vision.VideoPositionsPerSecond <= 0)
        {
            return slice;
        }

        float t = slice * secondsPerSlice;
        t *= vision.VideoPositionsPerSecond;
        return (int)t;
    }

    /// <summary>
    /// transformers' <c>get_chunked_index</c>: (start, end) ranges of <paramref name="values"/> (non-decreasing) such that range j starts at the first value
    /// ≥ j · <paramref name="perChunk"/> after range j − 1's start; the chunk advances by one per value at most.
    /// </summary>
    internal static List<(int Start, int End)> ChunkedIndex(int[] values, int perChunk)
    {
        var chunks = new List<(int, int)>();
        int start = 0;
        int current = 1;
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] >= current * perChunk)
            {
                chunks.Add((start, i));
                start = i;
                current++;
            }
        }

        chunks.Add((start, values.Length));
        return chunks;
    }

    /// <summary>
    /// Offset from the image's first position of row <paramref name="row"/> with grouped image positions: the begin row 0, every grid row 1 (0
    /// without boundary rows), the end row 2.
    /// </summary>
    private static int GroupedOffset(VisionParameters vision, PreprocessedImage image, int row)
    {
        if (!vision.ImageBoundary)
        {
            return 0;
        }

        return row == 0 ? 0 : row == image.TokenCount - 1 ? 2 : 1;
    }

    /// <summary>
    /// The positions of row <paramref name="row"/> of an image with sequential image positions: <paramref name="sequential"/> on the first axis;
    /// a grid row (or its separator, at column = merged width) has (column, row, image ordinal) on the other axes, a begin / end row its
    /// sequential position on every axis.
    /// </summary>
    private static void SequentialPosition(VisionParameters vision, PreprocessedImage image, int row, int ordinal, int sequential, Span<int> axes)
    {
        int boundary = vision.ImageBoundary ? 1 : 0;
        if (vision.ImageBoundary && (row == 0 || row == image.TokenCount - 1))
        {
            axes.Fill(sequential);
            return;
        }

        int width = image.MergedWidth + (vision.RowSeparator ? 1 : 0);
        int k = row - boundary;
        axes[0] = sequential;
        axes[1] = k % width;
        axes[2] = k / width;
        axes[3] = ordinal;
    }

    /// <summary>
    /// A prefix language model (<see cref="VisionParameters.PrefixImageAttention"/>, PaliGemma): the images' rows go first, then the prompt's
    /// text tokens in order (PaliGemmaProcessor puts the image tokens before <c>&lt;bos&gt;</c> and the prompt wherever the template rendered the
    /// placeholders), every row takes the next position, and every row sees the rest of the prompt (<see cref="MultimodalPrompt.Lookahead"/>).
    /// </summary>
    private static MultimodalPrompt Prefix(ReadOnlySpan<int> tokens, IReadOnlyList<PreprocessedImage> images, int imagePad, VisionParameters vision,
        MultimodalContext context, int startPosition, int axes, int textAxes)
    {
        var ordered = new int[tokens.Length];
        int k = 0;
        foreach (var t in tokens)
        {
            if (t == imagePad)
            {
                ordered[k++] = t;
            }
        }

        foreach (var t in tokens)
        {
            if (t != imagePad)
            {
                ordered[k++] = t;
            }
        }

        var prompt = Sequential(ordered, images, imagePad, vision, context, startPosition, axes, textAxes);
        var lookahead = new int[prompt.Length];
        for (int r = 0; r < lookahead.Length; r++)
        {
            lookahead[r] = lookahead.Length - 1 - r;
        }

        return new MultimodalPrompt
        {
            Tokens = prompt.Tokens, ImageIndex = prompt.ImageIndex, ImageRow = prompt.ImageRow, Positions = prompt.Positions, PositionAxes = prompt.PositionAxes,
            NextPosition = prompt.NextPosition, MediaWeights = prompt.MediaWeights, Lookahead = lookahead,
        };
    }

    /// <summary>
    /// One position axis: every row, text or image, takes the next position. With <see cref="VisionParameters.ImageBeginToken"/> and
    /// <see cref="VisionParameters.ImageEndToken"/> (Gemma 3, Gemma 4) the image's rows are framed by those tokens, as the model's processor does.
    /// Tiled images (<see cref="VisionParameters.Idefics3TileLayout"/>) interleave their tiles' rows with the layout's text tokens. With several
    /// position axes (<paramref name="axes"/>) the position goes on the first <paramref name="textAxes"/> of them, as for text.
    /// </summary>
    private static MultimodalPrompt Sequential(ReadOnlySpan<int> tokens, IReadOnlyList<PreprocessedImage> images, int imagePad, VisionParameters? vision,
        MultimodalContext context, int startPosition, int axes, int textAxes)
    {
        int begin = vision is { ImageBeginToken.Length: > 0 } ? context.RequireToken(vision.ImageBeginToken) : -1;
        int end = vision is { ImageEndToken.Length: > 0 } ? context.RequireToken(vision.ImageEndToken) : -1;
        bool tiled = vision?.TileLayout == VisionParameters.Idefics3TileLayout;
        bool lfm2 = vision?.TileLayout == VisionParameters.Lfm2TileLayout;
        bool minicpmv = vision?.TileLayout == VisionParameters.MiniCpmVTileLayout;
        bool llama4 = vision?.TileLayout == VisionParameters.Llama4TileLayout;
        bool kimiK31 = vision?.ImagePrompt == VisionParameters.KimiK31ImagePrompt;
        int mediaEnd = kimiK31 ? context.RequireToken(KimiMediaEnd) : -1;
        var toks = new List<int>(tokens.Length);
        var imageIndex = new List<int>(tokens.Length);
        var imageRow = new List<int>(tokens.Length);

        void Text(int token)
        {
            toks.Add(token);
            imageIndex.Add(-1);
            imageRow.Add(-1);
        }

        void Rows(int img, int first, int count)
        {
            for (int i = first; i < first + count; i++)
            {
                toks.Add(0);
                imageIndex.Add(img);
                imageRow.Add(i);
            }
        }

        int img = 0;
        int skip = -1;
        for (int k = 0; k < tokens.Length; k++)
        {
            int t = tokens[k];
            if (t != imagePad)
            {
                if (k != skip)
                {
                    Text(t);
                }

                continue;
            }

            var im = images[img];
            if (kimiK31)
            {
                KimiK31Layout(context, im, img, toks, imageIndex, imageRow, Text, Rows);
                if (k + 1 < tokens.Length && tokens[k + 1] == mediaEnd)
                {
                    // The frame's own end token: the layout wrote it.
                    skip = k + 1;
                }

                img++;
                continue;
            }

            if (tiled)
            {
                Idefics3Layout(vision!, context, im, img, Text, Rows);
                img++;
                continue;
            }

            if (lfm2)
            {
                Lfm2Layout(vision!, context, im, img, Text, Rows);
                img++;
                continue;
            }

            if (minicpmv)
            {
                MiniCpmVLayout(vision!, context, im, img, Text, Rows);
                img++;
                continue;
            }

            if (llama4)
            {
                Llama4Layout(vision!, context, im, img, Text, Rows);
                img++;
                continue;
            }

            if (begin >= 0)
            {
                Text(begin);
            }

            Rows(img, 0, im.TokenCount);
            if (end >= 0)
            {
                Text(end);
            }

            img++;
        }

        int rows = toks.Count;
        var pos = new int[rows * axes];
        int nextPosition = startPosition + rows;
        if (minicpmv && vision!.ImagePositions == VisionParameters.CanvasImagePositions && axes >= 3)
        {
            nextPosition = MiniCpmVCanvasPositions.Assign(toks, imageIndex, images, context, startPosition, axes, pos);
        }
        else
        {
            for (int r = 0; r < rows; r++)
            {
                pos.AsSpan(r * axes, textAxes).Fill(startPosition + r);
            }
        }

        return new MultimodalPrompt
        {
            Tokens = [.. toks], ImageIndex = [.. imageIndex], ImageRow = [.. imageRow], Positions = pos, PositionAxes = axes, NextPosition = nextPosition,
        };
    }

    private const string KimiMediaBegin = "<|media_begin|>";
    private const string KimiMediaContent = "<|media_content|>";
    private const string KimiMediaEnd = "<|media_end|>";

    /// <summary>
    /// Kimi K3.1's layout (<see cref="VisionParameters.KimiK31ImagePrompt"/>; the processor's <c>make_image_prompt</c>, llama.cpp's
    /// <c>has_prompt_img_size</c>): <c>&lt;|media_begin|&gt;</c>, the tokens of <c>image {width}x{height}</c> with the image's original size,
    /// <c>&lt;|media_content|&gt;</c>, the image rows, <c>&lt;|media_end|&gt;</c>. A <c>&lt;|media_begin|&gt;</c> … <c>&lt;|media_content|&gt;</c>
    /// frame the prompt already wrote right before the placeholder (a processor-rendered prompt, or K2.5's template) is replaced, as is the
    /// <c>&lt;|media_end|&gt;</c> after it (the caller skips that one).
    /// </summary>
    private static void KimiK31Layout(MultimodalContext context, PreprocessedImage image, int img, List<int> toks, List<int> imageIndex,
        List<int> imageRow, Action<int> text, Action<int, int, int> rows)
    {
        int begin = context.RequireToken(KimiMediaBegin);
        int content = context.RequireToken(KimiMediaContent);
        if (toks.Count > 0 && toks[^1] == content && imageIndex[^1] < 0)
        {
            for (int i = toks.Count - 2; i >= 0 && imageIndex[i] < 0; i--)
            {
                if (toks[i] == begin)
                {
                    toks.RemoveRange(i, toks.Count - i);
                    imageIndex.RemoveRange(i, imageIndex.Count - i);
                    imageRow.RemoveRange(i, imageRow.Count - i);
                    break;
                }

                if (toks[i] == content)
                {
                    break;
                }
            }
        }

        if (image.OriginalWidth <= 0 || image.OriginalHeight <= 0)
        {
            throw new ArgumentException("Kimi K3.1's image prompt needs the original image size (images preprocessed by VisionPreprocessor.Process).");
        }

        text(begin);
        foreach (int id in context.Encode(string.Create(CultureInfo.InvariantCulture, $"image {image.OriginalWidth}x{image.OriginalHeight}")))
        {
            text(id);
        }

        text(content);
        rows(img, 0, image.TokenCount);
        text(context.RequireToken(KimiMediaEnd));
    }

    /// <summary>
    /// A plain-text piece of the MiniCPM-V layout (an image-id digit, the newline between slice rows): its single token where the tokenizer has
    /// one, else the text as the tokenizer encodes it. MiniCPM-V 4.0's HF tokenizer (legacy SentencePiece) prepends <c>▁</c> to every text segment
    /// after a special token, so its processor's prompt holds <c>▁ 0</c> and <c>▁ \n</c> there; its GGUF (<c>add_space_prefix</c> false) has single tokens.
    /// </summary>
    private static void MiniCpmVText(MultimodalContext context, string piece, Action<int> text)
    {
        if (context.LookupToken(piece) is int id)
        {
            text(id);
            return;
        }

        if (context.EncodeText is null)
        {
            throw new InvalidOperationException($"The tokenizer has no token '{piece}'.");
        }

        foreach (int t in context.Encode(piece))
        {
            text(t);
        }
    }

    /// <summary>
    /// The MiniCPM-V layout (MiniCPMV4_6Processor / MiniCPMVImageProcessor with image ids): <c>&lt;image_id&gt;i&lt;/image_id&gt;</c> (the image's ordinal in
    /// the prompt; without <see cref="VisionParameters.ImageId"/> none), <c>&lt;image&gt;</c>, the overview's rows, <c>&lt;/image&gt;</c>, then per slice
    /// <c>&lt;slice&gt;</c>, its rows and <c>&lt;/slice&gt;</c>, a newline between slice rows. MiniCPM-Llama3-V 2.5 (<see cref="VisionParameters.ImageSliceFrame"/>)
    /// frames the slices as <c>&lt;slice&gt;</c>, per slice <c>&lt;image&gt;</c> rows <c>&lt;/image&gt;</c> (newlines between slice rows), <c>&lt;/slice&gt;</c>.
    /// The overview is the first view (its rows: the resampler's queries, else its attention window's patches over the merge unit).
    /// </summary>
    private static void MiniCpmVLayout(VisionParameters vision, MultimodalContext context, PreprocessedImage image, int img, Action<int> text,
        Action<int, int, int> rows)
    {
        if (vision.ImageId)
        {
            text(context.RequireToken("<image_id>"));
            foreach (char digit in img.ToString(CultureInfo.InvariantCulture))
            {
                MiniCpmVText(context, digit.ToString(), text);
            }

            text(context.RequireToken("</image_id>"));
        }

        int slices = image.TileColumns * image.TileRows;
        int overview = slices == 0 ? image.TokenCount : vision.ResamplerQueries > 0 ? vision.ResamplerQueries : image.WindowSpans[1] / vision.MergeUnit;
        int imageBegin = context.RequireToken(vision.ImageBeginToken);
        int imageEnd = context.RequireToken(vision.ImageEndToken);
        text(imageBegin);
        rows(img, 0, overview);
        text(imageEnd);
        if (slices == 0)
        {
            return;
        }

        int perSlice = (image.TokenCount - overview) / slices;
        int sliceBegin = context.RequireToken("<slice>");
        int sliceEnd = context.RequireToken("</slice>");
        bool imageFrames = vision.SliceFrame == VisionParameters.ImageSliceFrame;
        int row = overview;
        if (imageFrames)
        {
            text(sliceBegin);
        }

        for (int r = 0; r < image.TileRows; r++)
        {
            if (r > 0)
            {
                MiniCpmVText(context, "\n", text);
            }

            for (int c = 0; c < image.TileColumns; c++)
            {
                text(imageFrames ? imageBegin : sliceBegin);
                rows(img, row, perSlice);
                row += perSlice;
                text(imageFrames ? imageEnd : sliceEnd);
            }
        }

        if (imageFrames)
        {
            text(sliceEnd);
        }
    }

    /// <summary>
    /// The Llama 4 layout (Llama4Processor._prompt_split_image): <c>&lt;|image_start|&gt;</c>, for a tiled image per tile row its tiles' rows with
    /// <c>&lt;|tile_x_separator|&gt;</c> between two tiles and <c>&lt;|tile_y_separator|&gt;</c> after the row, then <c>&lt;|image|&gt;</c>, the global
    /// view's rows (an untiled image's only tile) and <c>&lt;|image_end|&gt;</c>.
    /// </summary>
    private static void Llama4Layout(VisionParameters vision, MultimodalContext context, PreprocessedImage image, int img, Action<int> text,
        Action<int, int, int> rows)
    {
        text(context.RequireToken(vision.ImageBeginToken));
        int tiles = image.TileColumns * image.TileRows;
        int perView = image.TokenCount / (tiles + 1);
        int row = 0;
        if (tiles > 0)
        {
            int x = context.RequireToken("<|tile_x_separator|>");
            int y = context.RequireToken("<|tile_y_separator|>");
            for (int r = 0; r < image.TileRows; r++)
            {
                for (int c = 0; c < image.TileColumns; c++)
                {
                    rows(img, row, perView);
                    row += perView;
                    if (c < image.TileColumns - 1)
                    {
                        text(x);
                    }
                }

                text(y);
            }
        }

        text(context.RequireToken(vision.TileGlobalToken));
        rows(img, row, image.TokenCount - row);
        text(context.RequireToken(vision.ImageEndToken));
    }

    /// <summary>
    /// The LFM2-VL layout (Lfm2VlProcessor with image special tokens): <c>&lt;|image_start|&gt;</c>, per tile <c>&lt;|img_row_r_col_c|&gt;</c> and
    /// its rows, <c>&lt;|img_thumbnail|&gt;</c> and the thumbnail's rows (when there is one), <c>&lt;|image_end|&gt;</c>; an untiled image is only its
    /// framed rows.
    /// </summary>
    private static void Lfm2Layout(VisionParameters vision, MultimodalContext context, PreprocessedImage image, int img, Action<int> text,
        Action<int, int, int> rows)
    {
        text(context.RequireToken(vision.ImageBeginToken));
        int row = 0;
        if (image.TileColumns > 0)
        {
            int side = vision.TileSize / (vision.PatchSize * vision.SpatialMergeSize);
            for (int r = 0; r < image.TileRows; r++)
            {
                for (int c = 0; c < image.TileColumns; c++)
                {
                    text(context.RequireToken($"<|img_row_{r + 1}_col_{c + 1}|>"));
                    rows(img, row, side * side);
                    row += side * side;
                }
            }

            if (row < image.TokenCount)
            {
                text(context.RequireToken(vision.TileGlobalToken));
            }
        }

        rows(img, row, image.TokenCount - row);
        text(context.RequireToken(vision.ImageEndToken));
    }

    /// <summary>
    /// The Idefics3 / SmolVLM layout of a tiled image (the processor's prompt): per tile <c>&lt;fake_token_around_image&gt;&lt;row_r_col_c&gt;</c>
    /// and its rows, a newline after every tile row but the last, then <c>\n\n&lt;fake_token_around_image&gt;&lt;global-img&gt;</c>, the overview's
    /// rows and <c>&lt;fake_token_around_image&gt;</c>; an image without tiles is only the framed overview.
    /// </summary>
    private static void Idefics3Layout(VisionParameters vision, MultimodalContext context, PreprocessedImage image, int img, Action<int> text,
        Action<int, int, int> rows)
    {
        int fake = context.RequireToken(vision.ImageBeginToken);
        int global = context.RequireToken(vision.TileGlobalToken);
        int perView = image.TokenCount / (image.TileColumns * image.TileRows + 1);
        int row = 0;
        if (image.TileColumns > 0)
        {
            int newline = context.RequireToken("\n");
            for (int r = 0; r < image.TileRows; r++)
            {
                for (int c = 0; c < image.TileColumns; c++)
                {
                    text(fake);
                    text(context.RequireToken($"<row_{r + 1}_col_{c + 1}>"));
                    rows(img, row, perView);
                    row += perView;
                }

                if (r < image.TileRows - 1)
                {
                    text(newline);
                }
            }

            text(context.RequireToken("\n\n"));
        }

        text(fake);
        text(global);
        rows(img, row, perView);
        text(fake);
    }
}
