using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tokenizers;
using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Image prompts for the <c>InferenceEngine</c>: expands the image placeholders of a tokenized prompt into the rows the architecture
/// defines (<see cref="IMultimodalArchitecture"/>), with each image as <see cref="GenerationRequest.PromptMedia"/> whose rows the engine encodes
/// with this object's <see cref="VisionEncoder"/> right before the prompt chunk that needs them, the M-RoPE positions as
/// <see cref="GenerationRequest.PromptPositions"/> and an explicit lookahead (PaliGemma's prefix) as <see cref="GenerationRequest.PromptLookahead"/>. The engine's decoder must take media rows (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with
/// media input). <see cref="WithImages"/> is thread-safe (preprocessing and hashing run on the caller's thread); the engine alone calls
/// <see cref="Encode"/>.
/// </summary>
public sealed class ImagePrompts : IMediaEncoder, IDisposable
{
    private readonly VisionEncoder _encoder;
    private readonly ITokenizer _tokenizer;
    private readonly IMultimodalArchitecture _architecture;
    private readonly bool _ownsEncoder;
    // The last split video slice encoded (its parts may be encoded in separate prompt chunks); only the engine calls Encode.
    private PreprocessedImage? _lastImage;
    private PooledBuffer<float>? _lastRows;   // rented from the encoder's pool, disposed once its last part is copied out

    /// <summary>Creates the prompt builder over a model's vision encoder.</summary>
    /// <param name="encoder">The vision encoder (<see cref="LlmModel.CreateVisionEncoder"/>).</param>
    /// <param name="tokenizer">The model's tokenizer (finds the placeholder tokens).</param>
    /// <param name="ownsEncoder">Dispose <paramref name="encoder"/> with this object.</param>
    /// <exception cref="NotSupportedException">The architecture has no multimodal prompt assembly.</exception>
    public ImagePrompts(VisionEncoder encoder, ITokenizer tokenizer, bool ownsEncoder = false)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(tokenizer);
        _encoder = encoder;
        _tokenizer = tokenizer;
        _ownsEncoder = ownsEncoder;
        _architecture = encoder.Multimodal
            ?? throw new NotSupportedException($"Architecture '{encoder.Definition.Architecture}' has no multimodal prompt support.");
    }

    /// <summary>The vision encoder.</summary>
    public VisionEncoder Encoder => _encoder;

    /// <inheritdoc/>
    public int EmbeddingWidth => _encoder.EmbeddingSize;

    /// <summary>Device memory of the vision encoder (its weights and activations).</summary>
    public long DeviceMemoryBytes => _encoder.Compiled.ResidentMemoryBytes;

    /// <summary>
    /// The request with its prompt's image and video placeholders expanded: <see cref="GenerationRequest.PromptTokens"/> holds one placeholder token per
    /// image and per video (<see cref="VisionParameters.VideoToken"/>; in order, as the chat template renders them); the result has one row per image
    /// embedding, the images as <see cref="GenerationRequest.PromptMedia"/>, and the architecture's positions and media weights. Each video becomes its
    /// slices' rows, each slice (or the part of it between two audio chunks) one <see cref="GenerationRequest.PromptMedia"/>; a video with an audio track gets
    /// <paramref name="videoAudioRows"/> placeholder rows for it, interleaved with its frames' rows (models that take audio in video), which
    /// <see cref="AudioPrompts.WithVideoAudio"/> fills afterwards. A request without images and videos is returned as is.
    /// </summary>
    /// <param name="request">The request with placeholder tokens.</param>
    /// <param name="images">The images, in placeholder order.</param>
    /// <param name="videos">The videos, in placeholder order; null = none.</param>
    /// <param name="videoAudioRows">
    /// Per video, the embedding rows of its audio track (<see cref="AudioPrompts.RowsFor"/>; 0 = no track in the prompt); null = none for every video.
    /// </param>
    /// <param name="imageTokens">
    /// Per image, the most output tokens it becomes (a per-request budget, #2115: larger images are scaled down; capped by the encoder's compiled bound,
    /// <see cref="VisionEncoder.MaxImageTokens"/>), or null for the compiled bound; null = the compiled bound for every image.
    /// </param>
    /// <exception cref="ArgumentException">The number of placeholders differs from the number of images or videos, or <paramref name="imageTokens"/> has
    /// another count than <paramref name="images"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A budget of <paramref name="imageTokens"/> is not positive.</exception>
    /// <exception cref="NotSupportedException">Videos (or audio in video) were given and the model takes none.</exception>
    public GenerationRequest WithImages(GenerationRequest request, IReadOnlyList<RgbImage> images, IReadOnlyList<VideoClip>? videos = null,
        IReadOnlyList<int>? videoAudioRows = null, IReadOnlyList<int?>? imageTokens = null)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(images);
        videos ??= [];
        if (videoAudioRows is not null && videoAudioRows.Count != videos.Count)
        {
            throw new ArgumentException("One audio row count per video is needed.", nameof(videoAudioRows));
        }

        if (imageTokens is not null && imageTokens.Count != images.Count)
        {
            throw new ArgumentException("One token budget per image is needed.", nameof(imageTokens));
        }

        if (images.Count == 0 && videos.Count == 0)
        {
            return request;
        }

        var preprocessed = images.Select((image, i) => _encoder.PreprocessWithin(image, imageTokens?[i])).ToList();
        var processedVideos = new List<PreprocessedVideo>(videos.Count);
        for (int v = 0; v < videos.Count; v++)
        {
            var video = _encoder.Preprocessor.ProcessVideo(videos[v]);
            processedVideos.Add(videoAudioRows is { } audioRows && audioRows[v] > 0 ? new PreprocessedVideo
            {
                Slices = video.Slices, SecondsPerSlice = video.SecondsPerSlice, AudioRows = audioRows[v],
            } : video);
        }

        // Image indices of the layout: the images, then every video's slices.
        var all = preprocessed.Concat(processedVideos.SelectMany(v => v.Slices)).ToList();
        var hashes = all.Select(Hash).ToArray();
        var context = new MultimodalContext(_encoder.Definition, LookupToken) { EncodeText = text => _tokenizer.Encode(text, addSpecial: false, parseSpecial: false) };
        var prompt = _architecture.Assemble(context, request.PromptTokens.Span, preprocessed, processedVideos, 0);
        var media = new List<PromptMedia>(all.Count);
        var placed = new int[all.Count];
        int row = 0;
        while (row < prompt.Length)
        {
            int image = prompt.ImageIndex[row];
            if (image < 0)
            {
                row++;
                continue;
            }

            // A run of the image's rows in encoder order (an image whole; a video slice possibly split by audio chunks).
            int start = row;
            int first = prompt.ImageRow[row];
            while (row < prompt.Length && prompt.ImageIndex[row] == image && prompt.ImageRow[row] == first + (row - start))
            {
                row++;
            }

            var pre = all[image];
            int rows = row - start;
            if (first + rows > pre.TokenCount)
            {
                throw new NotSupportedException($"The architecture placed {first + rows} rows of an image whose encoder gives {pre.TokenCount}.");
            }

            bool whole = first == 0 && rows == pre.TokenCount;
            if (!whole && images.Count > image)
            {
                throw new NotSupportedException("The architecture lays an image's rows out of order; the engine takes them in encoder order.");
            }

            media.Add(new PromptMedia(start, new ImageMedia(this, pre, first, rows, whole ? hashes[image] : MediaContent.PartHash(hashes[image], first, rows))));
            placed[image] += rows;
        }

        // Every image's rows exactly once.
        for (int i = 0; i < all.Count; i++)
        {
            if (placed[i] != all[i].TokenCount)
            {
                throw new NotSupportedException($"The architecture placed {placed[i]} rows of an image whose encoder gives {all[i].TokenCount}.");
            }
        }

        return request with
        {
            PromptTokens = prompt.Tokens,
            PromptMedia = media,
            PromptPositions = prompt.Positions,
            NextPosition = prompt.NextPosition,
            PromptMediaWeights = prompt.MediaWeights,
            PromptLookahead = prompt.Lookahead,
        };
    }

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">A content was not created by this object.</exception>
    public IReadOnlyList<float[]> Encode(IReadOnlyList<MediaContent> contents)
    {
        ArgumentNullException.ThrowIfNull(contents);
        var rows = new float[contents.Count][];
        int width = _encoder.EmbeddingSize;
        for (int i = 0; i < contents.Count; i++)
        {
            if (contents[i] is not ImageMedia image || image.Owner != this)
            {
                throw new ArgumentException("The content was not created by this image prompt builder.", nameof(contents));
            }

            if (image.Whole)
            {
                // The engine keeps the rows (its media cache), so they are a fresh array rather than a pooled buffer and a copy.
                rows[i] = _encoder.EncodeToArray(image.Image);
                continue;
            }

            // A part of a split video slice: the slice is encoded once for its parts (they may come in separate prompt chunks).
            if (!ReferenceEquals(_lastImage, image.Image))
            {
                ReleaseLastRows();
                _lastRows = _encoder.Encode(image.Image);
                _lastImage = image.Image;
            }

            rows[i] = _lastRows!.Span.Slice(image.FirstRow * width, image.Rows * width).ToArray();
            if (image.FirstRow + image.Rows == image.Image.TokenCount)
            {
                ReleaseLastRows();
            }
        }

        return rows;
    }

    private void ReleaseLastRows()
    {
        _lastRows?.Dispose();
        _lastRows = null;
        _lastImage = null;
    }

    /// <summary>Returns the rows of a split slice still held and disposes the vision encoder when owned.</summary>
    public void Dispose()
    {
        ReleaseLastRows();
        if (_ownsEncoder)
        {
            _encoder.Dispose();
        }
    }

    private int? LookupToken(string text)
    {
        using var ids = new PooledBufferWriter<int>(initialCapacity: 8);
        return _tokenizer.Encode(text, ids, addSpecial: false, parseSpecial: true) == 1 ? ids.WrittenSpan[0] : null;
    }

    /// <summary>128 bits of SHA-256 of everything the encoder's output depends on: the preprocessed pixels, the grid and the output layout.</summary>
    private static UInt128 Hash(PreprocessedImage image)
    {
        using var sha = Sha256.Create();
        Span<int> header = [image.Width, image.Height, image.GridHeight, image.GridWidth, image.MergedHeight, image.MergedWidth, image.TileColumns, image.TileRows];
        sha.AppendData(MemoryMarshal.AsBytes(header));
        sha.AppendData(MemoryMarshal.AsBytes(image.Patches.AsSpan()));
        sha.AppendData(MemoryMarshal.AsBytes(image.Layout.AsSpan()));
        Span<byte> digest = stackalloc byte[32];
        sha.GetHashAndReset(digest);
        return MemoryMarshal.Read<UInt128>(digest);
    }
}
