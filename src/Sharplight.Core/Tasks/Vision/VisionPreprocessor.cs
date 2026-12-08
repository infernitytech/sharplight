using Sharplight.Tensors;
using Sharplight.Video;

namespace Sharplight.Vision;

/// <summary>
/// Turns raw RGB pixels into the inputs of a model's vision encoder, driven only by the canonical
/// <see cref="VisionParameters"/>: aspect-preserving "smart" resize to a multiple of patch_size·merge_size within the
/// pixel bounds, or to the fixed square <c>image_size</c> (antialiased bicubic), per-channel normalization, patchification (the still image is repeated to fill
/// temporal_patch_size frames) in spatial-merge-window order (window by window when the tower has windowed attention), plus the position inputs (row/col per patch and the
/// bilinear taps into the learned position grid, align_corners semantics) and, for towers with row separators or boundary rows, the output
/// layout. Two-stage towers of fixed-size views (<see cref="VisionParameters.Sam"/>) get a global view and local tiles instead (see
/// <see cref="PreprocessedImage.TileColumns"/>).
/// </summary>
internal sealed class VisionPreprocessor(VisionParameters p, ImageTokenLimits? limits = null)
{
    /// <summary>The vision tower parameters this preprocessor follows.</summary>
    public VisionParameters Parameters => p;

    /// <summary>
    /// Output tokens of one image this preprocessor resizes within: <see cref="ImageTokenLimits.MaxTokens"/>, else the model's own pixel budget
    /// (<see cref="VisionParameters.MaxPixels"/>, rounded up to whole tokens); null when neither bounds it.
    /// </summary>
    internal int? TokenBudget
    {
        get
        {
            if (limits?.MaxTokens is int xt)
            {
                return xt;
            }

            long unit = (long)p.PatchSize * p.SpatialMergeSize * p.PatchSize * p.SpatialMergeSize;
            return p.MaxPixels > 0 && unit > 0 ? (int)Math.Min(int.MaxValue, (p.MaxPixels + unit - 1) / unit) : null;
        }
    }

    /// <summary>
    /// This preprocessor with images resized within at most <paramref name="maxTokens"/> output tokens (a per-request budget, #2115): itself when that is
    /// not below <see cref="TokenBudget"/>, else a copy whose token limit is <paramref name="maxTokens"/> (its lower limit capped by it too). Towers with a
    /// fixed image size or tile grid ignore the limit.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxTokens"/> is not positive.</exception>
    internal VisionPreprocessor Within(int maxTokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        if (TokenBudget is int budget && maxTokens >= budget)
        {
            return this;
        }

        int? minTokens = limits?.MinTokens is int mt ? Math.Min(mt, maxTokens) : null;
        return new VisionPreprocessor(p, new ImageTokenLimits(minTokens, maxTokens));
    }

    /// <summary>Target size in pixels for an input size (smart resize).</summary>
    internal (int Width, int Height) TargetSize(int width, int height)
    {
        if (p.ImageSize > 0)
        {
            // A fixed square (CogVLM), whatever the aspect ratio.
            return (p.ImageSize, p.ImageSize);
        }

        int factor = p.PatchSize * p.SpatialMergeSize;
        long unit = (long)factor * factor;
        long minPixels = limits?.MinTokens is int mt ? mt * unit : p.MinPixels;
        long maxPixels = limits?.MaxTokens is int xt ? xt * unit : p.MaxPixels;
        double h = height;
        double w = width;
        if (p.ResizeMode == VisionParameters.FitBudgetResize)
        {
            // Gemma 4: the largest image within the pixel budget (also enlarging a small one), both sides rounded down to a multiple of the factor.
            double scale = Math.Sqrt((double)maxPixels / (h * w));
            int fh = (int)Math.Floor(scale * h / factor) * factor;
            int fw = (int)Math.Floor(scale * w / factor) * factor;
            int maxSide = (int)(maxPixels / unit) * factor;
            if (fh == 0 && fw == 0)
            {
                throw new ArgumentException($"Image {width}x{height} is too small for the pixel budget {maxPixels}.");
            }

            if (fh == 0)
            {
                fh = factor;
                fw = Math.Min((int)Math.Floor(w / h) * factor, maxSide);
            }
            else if (fw == 0)
            {
                fw = factor;
                fh = Math.Min((int)Math.Floor(h / w) * factor, maxSide);
            }

            return (fw, fh);
        }

        if (p.ResizeMode == VisionParameters.LongestEdgeResize)
        {
            // transformers' PixtralImageProcessor: shrunk (never enlarged) to fit longest_edge, sides floored, then rounded up to whole merge units.
            double ratio = Math.Max(h / p.LongestEdge, w / p.LongestEdge);
            int fh = ratio > 1 ? (int)Math.Floor(h / ratio) : height;
            int fw = ratio > 1 ? (int)Math.Floor(w / ratio) : width;
            int eh = Math.Max(factor, (fh + factor - 1) / factor * factor);
            int ew = Math.Max(factor, (fw + factor - 1) / factor * factor);
            if (maxPixels <= 0 || (long)eh * ew <= maxPixels)
            {
                return (ew, eh);
            }

            // Above the encoder's token bound: the smart resize's scale-down.
            double beta = Math.Sqrt(h * w / maxPixels);
            return (Math.Max(factor, (int)Math.Floor(w / beta / factor) * factor), Math.Max(factor, (int)Math.Floor(h / beta / factor) * factor));
        }

        return SmartSize(width, height, minPixels, maxPixels);
    }

    /// <summary>The smart resize of transformers' Qwen2-VL processors: sides rounded to multiples of patch_size·merge_size, the area within the bounds.</summary>
    private (int Width, int Height) SmartSize(int width, int height, long minPixels, long maxPixels)
    {
        int factor = p.PatchSize * p.SpatialMergeSize;
        double h = height;
        double w = width;
        // Python round() semantics (half to even), as the reference processors.
        int hBar = Math.Max(factor, (int)Math.Round(h / factor, MidpointRounding.ToEven) * factor);
        int wBar = Math.Max(factor, (int)Math.Round(w / factor, MidpointRounding.ToEven) * factor);
        if (maxPixels > 0 && (long)hBar * wBar > maxPixels)
        {
            double beta = Math.Sqrt(h * w / maxPixels);
            hBar = Math.Max(factor, (int)Math.Floor(h / beta / factor) * factor);
            wBar = Math.Max(factor, (int)Math.Floor(w / beta / factor) * factor);
        }
        else if (minPixels > 0 && (long)hBar * wBar < minPixels)
        {
            double beta = Math.Sqrt(minPixels / (h * w));
            hBar = (int)Math.Ceiling(h * beta / factor) * factor;
            wBar = (int)Math.Ceiling(w * beta / factor) * factor;
        }
        return (wBar, hBar);
    }

    /// <summary>
    /// Converts an image into encoder inputs. The input image is not modified.
    /// </summary>
    /// <param name="image">The decoded image.</param>
    /// <exception cref="ArgumentException">The image has no pixels or its byte count does not match its size.</exception>
    /// <exception cref="NotSupportedException">The tower does not take 3-channel input.</exception>
    public PreprocessedImage Process(RgbImage image)
    {
        var result = ProcessImage(image);
        result.OriginalWidth = image.Width;
        result.OriginalHeight = image.Height;
        return result;
    }

    private PreprocessedImage ProcessImage(RgbImage image)
    {
        image.Validate();
        if (p.InChannels != 3)
        {
            throw new NotSupportedException($"Only 3-channel images are supported (in_channels {p.InChannels}).");
        }

        if (p.Sam is not null)
        {
            return ViewPreprocessor.Process(p, image);
        }

        if (p.TileLayout == VisionParameters.Lfm2TileLayout)
        {
            return ProcessLfm2(image);
        }

        if (p.TileLayout == VisionParameters.InternVlTileLayout)
        {
            return ProcessInternVl(image);
        }

        if (p.TileLayout == VisionParameters.MiniCpmVTileLayout)
        {
            return ProcessMiniCpmV(image);
        }

        if (p.TileLayout == VisionParameters.Llama4TileLayout)
        {
            return ProcessLlama4(image);
        }

        if (p.TileSize > 0)
        {
            return ProcessTiles(image);
        }

        if (p.ResizeMode is VisionParameters.PadResize or VisionParameters.NavitResize)
        {
            return ProcessPadded(image);
        }

        var (tw, th) = TargetSize(image.Width, image.Height);
        byte[] px = image.Width == tw && image.Height == th ? image.Rgb.AsArray() : Resize(image.Rgb.AsArray(), image.Width, image.Height, tw, th, p.ResizeFilter, ImageReference);
        return Patchify(Normalize(px), tw, th);
    }

    /// <summary>
    /// Converts a video into encoder inputs as transformers' Qwen2-VL video processor does: every frame resized to one size by the smart resize within
    /// <see cref="VisionParameters.VideoMinPixels"/> … <see cref="VisionParameters.VideoMaxPixels"/> (the upper bound also capped by the encoder's token
    /// limit), normalized, the last frame repeated to a multiple of <see cref="VisionParameters.TemporalPatchSize"/> frames, and each group of that many
    /// frames patchified as one slice (an image whose patches hold the group's frames). The frames are used as given (no frame sampling).
    /// </summary>
    /// <param name="video">The decoded video.</param>
    /// <exception cref="ArgumentException">A frame has no pixels or its byte count does not match its size.</exception>
    /// <exception cref="NotSupportedException">The tower takes no video (<see cref="VisionParameters.TakesVideo"/>) or lays images out in views / tiles.</exception>
    public PreprocessedVideo ProcessVideo(VideoClip video)
    {
        ArgumentNullException.ThrowIfNull(video);
        if (!p.TakesVideo || p.InChannels != 3 || p.Sam is not null || p.TileLayout.Length > 0 || p.TileSize > 0 || p.ImageSize > 0
            || p.ResizeMode is VisionParameters.PadResize or VisionParameters.NavitResize or VisionParameters.FitBudgetResize or VisionParameters.LongestEdgeResize)
        {
            throw new NotSupportedException("This vision tower takes no video input.");
        }

        foreach (var frame in video.Frames)
        {
            frame.Validate();
        }

        int factor = p.PatchSize * p.SpatialMergeSize;
        long unit = (long)factor * factor;
        long maxPixels = p.VideoMaxPixels;
        if (limits?.MaxTokens is int xt && (maxPixels <= 0 || xt * unit < maxPixels))
        {
            maxPixels = xt * unit;
        }

        long minPixels = Math.Min(p.VideoMinPixels, maxPixels > 0 ? maxPixels : long.MaxValue);
        int width = video.Frames[0].Width;
        int height = video.Frames[0].Height;
        var (tw, th) = SmartSize(width, height, minPixels, maxPixels);
        var frames = video.Frames.Select(f => Normalize(f.Width == tw && f.Height == th ? f.Rgb.AsArray()
            : Resize(f.Rgb.AsArray(), f.Width, f.Height, tw, th, p.ResizeFilter, VideoReference))).ToList();
        int tp = Math.Max(1, p.TemporalPatchSize);
        while (frames.Count % tp != 0)
        {
            frames.Add(frames[^1]);
        }

        var slices = new PreprocessedImage[frames.Count / tp];
        for (int s = 0; s < slices.Length; s++)
        {
            var slice = Patchify(frames.GetRange(s * tp, tp).ToArray(), tw, th);
            slice.OriginalWidth = width;
            slice.OriginalHeight = height;
            slices[s] = slice;
        }

        return new PreprocessedVideo { Slices = slices, SecondsPerSlice = (float)(tp / video.FramesPerSecond) };
    }

    /// <summary>
    /// Converts already sampled video frames as transformers' Qwen3-VL video processor does with <c>do_sample_frames=False</c> (its
    /// <c>cap_pixels_per_frame</c> off): one size for every frame by Qwen3-VL's <c>smart_resize</c> over the whole clip — sides rounded to
    /// multiples of patch_size·merge_size, and (frame count rounded half to even to a multiple of temporal_patch_size) · area kept within
    /// <paramref name="minPixels"/> … <paramref name="maxPixels"/>, the rescale factor taken from the real frame count — each frame resized with
    /// the video resize (<see cref="VisionParameters.VideoResizeReference"/>), normalized, the last frame repeated to a multiple of
    /// temporal_patch_size, and every group patchified as one slice (an image whose patches hold the group's frames; transformers'
    /// <c>video_grid_thw</c> [slices, h, w]).
    /// </summary>
    /// <param name="frames">The frames, all of one size, at least temporal_patch_size of them.</param>
    /// <param name="minPixels">The processor's <c>size.shortest_edge</c>: the lower bound of all frames' pixels together.</param>
    /// <param name="maxPixels">The processor's <c>size.longest_edge</c>: the upper bound of all frames' pixels together.</param>
    /// <exception cref="ArgumentException">Fewer frames than the temporal patch, frames of different sizes, or an aspect ratio above 200.</exception>
    /// <exception cref="NotSupportedException">The tower does not take 3-channel input.</exception>
    internal IReadOnlyList<PreprocessedImage> ProcessQwen3VideoFrames(IReadOnlyList<RgbImage> frames, long minPixels, long maxPixels)
    {
        ArgumentNullException.ThrowIfNull(frames);
        if (p.InChannels != 3)
        {
            throw new NotSupportedException($"Only 3-channel images are supported (in_channels {p.InChannels}).");
        }

        int tp = Math.Max(1, p.TemporalPatchSize);
        if (frames.Count < tp)
        {
            throw new ArgumentException($"Qwen3-VL's video processor needs at least {tp} frames, got {frames.Count}.", nameof(frames));
        }

        int width = frames[0].Width;
        int height = frames[0].Height;
        foreach (var frame in frames)
        {
            frame.Validate();
            if (frame.Width != width || frame.Height != height)
            {
                throw new ArgumentException($"Video frames must share one size: {frame.Width}x{frame.Height} after {width}x{height}.", nameof(frames));
            }
        }

        var (tw, th) = Qwen3VideoSize(frames.Count, width, height, minPixels, maxPixels);
        var normalized = frames.Select(f => Normalize(f.Width == tw && f.Height == th ? f.Rgb.AsArray()
            : Resize(f.Rgb.AsArray(), f.Width, f.Height, tw, th, p.ResizeFilter, VideoReference))).ToList();
        while (normalized.Count % tp != 0)
        {
            normalized.Add(normalized[^1]);
        }

        var slices = new PreprocessedImage[normalized.Count / tp];
        for (int s = 0; s < slices.Length; s++)
        {
            var slice = Patchify(normalized.GetRange(s * tp, tp).ToArray(), tw, th);
            slice.OriginalWidth = width;
            slice.OriginalHeight = height;
            slices[s] = slice;
        }

        return slices;
    }

    /// <summary>transformers' Qwen3-VL video <c>smart_resize</c> (video_processing_qwen3_vl.py) for <paramref name="frameCount"/> frames.</summary>
    internal (int Width, int Height) Qwen3VideoSize(int frameCount, int width, int height, long minPixels, long maxPixels)
    {
        int factor = p.PatchSize * p.SpatialMergeSize;
        int tp = Math.Max(1, p.TemporalPatchSize);
        double h = height;
        double w = width;
        if (height < factor || width < factor)
        {
            double scale = Math.Max((double)factor / height, (double)factor / width);
            h = (int)(height * scale);
            w = (int)(width * scale);
        }

        if (Math.Max(h, w) / Math.Min(h, w) > 200)
        {
            throw new ArgumentException($"A video frame's aspect ratio must be below 200, got {width}x{height}.");
        }

        // Python round() semantics (half to even), as the reference processor.
        long hBar = (long)Math.Round(h / factor, MidpointRounding.ToEven) * factor;
        long wBar = (long)Math.Round(w / factor, MidpointRounding.ToEven) * factor;
        long tBar = (long)Math.Round((double)frameCount / tp, MidpointRounding.ToEven) * tp;
        if (tBar * hBar * wBar > maxPixels)
        {
            double beta = Math.Sqrt(frameCount * h * w / maxPixels);
            hBar = Math.Max(factor, (long)Math.Floor(h / beta / factor) * factor);
            wBar = Math.Max(factor, (long)Math.Floor(w / beta / factor) * factor);
        }
        else if (tBar * hBar * wBar < minPixels)
        {
            double beta = Math.Sqrt(minPixels / (frameCount * h * w));
            hBar = (long)Math.Ceiling(h * beta / factor) * factor;
            wBar = (long)Math.Ceiling(w * beta / factor) * factor;
        }

        return ((int)wBar, (int)hBar);
    }

    /// <summary>
    /// <see cref="VisionParameters.PadResize"/> (Inkling 2): the image keeps its size and is padded on the right and bottom to multiples of
    /// patch_size·merge_size with <see cref="VisionParameters.PadValue"/>, normalized like the pixels (the processor pads before its fused rescale and
    /// normalization). Only an image whose padded area exceeds the pixel bound is first resized within it (as llama.cpp does; the reference processor
    /// never resizes). <see cref="VisionParameters.NavitResize"/> (MoonViT) first scales the image down by its own rule (<see cref="NavitSize"/>).
    /// </summary>
    private PreprocessedImage ProcessPadded(RgbImage image)
    {
        int factor = p.PatchSize * p.SpatialMergeSize;
        static int Align(int v, int f) => (v + f - 1) / f * f;
        long maxPixels = limits?.MaxTokens is int xt ? xt * (long)factor * factor : p.MaxPixels;
        int w = image.Width;
        int h = image.Height;
        byte[] px = image.Rgb.AsArray();
        if (p.ResizeMode == VisionParameters.NavitResize)
        {
            (w, h) = NavitSize(w, h, maxPixels);
            // The processor limits the content's patches; an extreme aspect ratio can still pad beyond the encoder's bound, then it shrinks further.
            long bound = maxPixels > 0 ? p.PaddedTokenBound((int)(maxPixels / ((long)factor * factor))) : long.MaxValue;
            while ((long)(Align(w, factor) / factor) * (Align(h, factor) / factor) > bound)
            {
                (w, h) = (Math.Max(1, (int)(w * 0.95)), Math.Max(1, (int)(h * 0.95)));
            }

            // The processor resizes even to the same size (PIL's bicubic of an unchanged size is the identity).
            px = w == image.Width && h == image.Height ? px : Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        }
        else if (maxPixels > 0 && (long)Align(w, factor) * Align(h, factor) > maxPixels)
        {
            (w, h) = TargetSize(image.Width, image.Height);
            px = Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        }

        int tw = Align(w, factor);
        int th = Align(h, factor);
        var normalized = Normalize(px);
        var values = new float[3 * tw * th];
        Span<float> pad = stackalloc float[3];
        for (int c = 0; c < 3; c++)
        {
            pad[c] = (p.PadValue / 255f - p.ImageMean[c]) / p.ImageStd[c];
        }

        for (int y = 0; y < th; y++)
        {
            for (int x = 0; x < tw; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    values[(y * tw + x) * 3 + c] = y < h && x < w ? normalized[(y * w + x) * 3 + c] : pad[c];
                }
            }
        }

        return Patchify(values, tw, th);
    }

    /// <summary>
    /// MoonViT's navit_resize_image (Kimi-VL, K2.5, K3.1): the scale min(1, √(P / (max(1, ⌊w/p⌋)·max(1, ⌊h/p⌋))), S·p / w, S·p / h) with P = max_pixels / p²
    /// patches (unlimited when max_pixels is 0) and S = <see cref="VisionParameters.ResizeSideLimit"/>, the sides truncated, at least 1 and at most S·p.
    /// </summary>
    internal (int Width, int Height) NavitSize(int width, int height, long maxPixels)
    {
        int ps = p.PatchSize;
        int side = p.ResizeSideLimit;
        double scale = Math.Min(1.0, Math.Min((double)side * ps / width, (double)side * ps / height));
        if (maxPixels > 0)
        {
            long patches = maxPixels / ((long)ps * ps);
            scale = Math.Min(scale, Math.Sqrt(patches / (Math.Max(1.0, width / ps) * Math.Max(1.0, height / ps))));
        }

        int w = Math.Min(Math.Max(1, (int)(width * scale)), side * ps);
        int h = Math.Min(Math.Max(1, (int)(height * scale)), side * ps);
        return (w, h);
    }

    // The resize semantics of images (VisionParameters.ResizeArithmetic / ResizePassOrder) and of video frames (VideoResizeArithmetic).
    private ImageResizeReference ImageReference => p.ImageResizeReference;

    private ImageResizeReference VideoReference => p.VideoResizeReference;

    // Normalization: (x/255 - mean) / std  ==  x * a + b.
    private float[] Normalize(byte[] px)
    {
        Span<float> a = stackalloc float[3];
        Span<float> b = stackalloc float[3];
        for (int c = 0; c < 3; c++)
        {
            a[c] = 1f / (255f * p.ImageStd[c]);
            b[c] = -p.ImageMean[c] / p.ImageStd[c];
        }
        var values = new float[px.Length];
        if (p.NormalizeBfloat16)
        {
            // Llama4ImageProcessor: x · (1/255) and then (x − mean) / std, each result rounded to bfloat16 (torch's bf16 arithmetic).
            for (int i = 0; i < px.Length; i += 3)
            {
                for (int c = 0; c < 3; c++)
                {
                    float rescaled = BFloat16.Round(px[i + c] * (1f / 255f));
                    values[i + c] = BFloat16.Round((rescaled - BFloat16.Round(p.ImageMean[c])) / BFloat16.Round(p.ImageStd[c]));
                }
            }

            return values;
        }

        for (int i = 0; i < px.Length; i += 3)
        {
            for (int c = 0; c < 3; c++)
            {
                values[i + c] = px[i + c] * a[c] + b[c];
            }
        }

        return values;
    }

    /// <summary>
    /// Size of a tiled tower's image before it is cut (Idefics3): the longer side resized to <see cref="VisionParameters.LongestEdge"/> (the shorter
    /// one truncated, then rounded up to even, at most 4096), then both sides rounded up to multiples of the tile size, the shorter one recomputed from
    /// the aspect ratio first.
    /// </summary>
    internal (int Width, int Height, int ResizedWidth, int ResizedHeight) TiledSize(int width, int height)
    {
        int L = p.LongestEdge;
        int T = p.TileSize;
        int w;
        int h;
        if (width >= height)
        {
            w = L;
            h = (int)(w / ((double)width / height));
            h += h % 2;
        }
        else
        {
            h = L;
            w = (int)(h * ((double)width / height));
            w += w % 2;
        }

        w = Math.Clamp(w, 1, 4096);
        h = Math.Clamp(h, 1, 4096);
        double aspect = (double)w / h;
        int rw;
        int rh;
        if (w >= h)
        {
            rw = (w + T - 1) / T * T;
            rh = ((int)(rw / aspect) + T - 1) / T * T;
        }
        else
        {
            rh = (h + T - 1) / T * T;
            rw = ((int)(rh * aspect) + T - 1) / T * T;
        }

        return (rw, rh, w, h);
    }

    /// <summary>Tiled towers (Idefics3): resizes the image, cuts it into tiles and adds the overview (see <see cref="VisionParameters.TileSize"/>).</summary>
    private PreprocessedImage ProcessTiles(RgbImage image)
    {
        int T = p.TileSize;
        var (rw, rh, w, h) = TiledSize(image.Width, image.Height);
        var resized = image.Width == w && image.Height == h ? image.Rgb.AsArray() : Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        var refined = w == rw && h == rh ? resized : Resize(resized, w, h, rw, rh, p.ResizeFilter, ImageReference);
        int columns = rw / T;
        int rows = rh / T;
        if (columns == 1 && rows == 1)
        {
            return PatchifyTiles(Normalize(refined), [], 0, 0);
        }

        var tiles = new List<float[]>();
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                var tile = new byte[3 * T * T];
                for (int y = 0; y < T; y++)
                {
                    Array.Copy(refined, 3 * ((r * T + y) * rw + c * T), tile, 3 * y * T, 3 * T);
                }

                tiles.Add(Normalize(tile));
            }
        }

        var overview = Resize(refined, rw, rh, T, T, p.ResizeFilter, ImageReference);
        return PatchifyTiles(Normalize(overview), tiles, columns, rows);
    }

    /// <summary>
    /// LFM2-VL's view sizes (Lfm2VlImageProcessor): the smart-resized size within the model's pixel bounds and, for an image too large for one
    /// view, the tile grid (columns, rows) closest to its aspect ratio; (0, 0) when the image is not tiled.
    /// </summary>
    internal (int Width, int Height, int Columns, int Rows) Lfm2Layout(int width, int height)
    {
        int factor = p.PatchSize * p.SpatialMergeSize;
        double h = height;
        double w = width;
        // Python round() (half to even) in double precision, as the processor.
        int hBar = Math.Max(factor, (int)Math.Round(h / factor, MidpointRounding.ToEven) * factor);
        int wBar = Math.Max(factor, (int)Math.Round(w / factor, MidpointRounding.ToEven) * factor);
        int sh = hBar;
        int sw = wBar;
        if ((long)hBar * wBar > p.MaxPixels)
        {
            double beta = Math.Sqrt(h * w / p.MaxPixels);
            sh = Math.Max(factor, (int)Math.Floor(h / beta / factor) * factor);
            sw = Math.Max(factor, (int)Math.Floor(w / beta / factor) * factor);
        }
        else if ((long)hBar * wBar < p.MinPixels)
        {
            double beta = Math.Sqrt(p.MinPixels / (h * w));
            sh = (int)Math.Ceiling(h * beta / factor) * factor;
            sw = (int)Math.Ceiling(w * beta / factor) * factor;
        }

        // The too-large test rounds the sides to merge units but bounds them below by one patch only.
        int th = Math.Max(p.PatchSize, (int)Math.Round(h / factor, MidpointRounding.ToEven) * factor);
        int tw = Math.Max(p.PatchSize, (int)Math.Round(w / factor, MidpointRounding.ToEven) * factor);
        bool tiled = p.MaxTiles > 1 && (double)th * tw > p.MaxPixels * (double)p.MaxPixelsTolerance;
        if (!tiled)
        {
            return (sw, sh, 0, 0);
        }

        // The grid closest to the aspect ratio among min_tiles..max_tiles tiles (fewest tiles first); a tie goes to the later grid when the image
        // covers more than half of its area.
        var ratios = new List<(int W, int H)>();
        for (int n = p.MinTiles; n <= p.MaxTiles; n++)
        {
            for (int gw = 1; gw <= n; gw++)
            {
                for (int gh = 1; gh <= n; gh++)
                {
                    if (gw * gh >= p.MinTiles && gw * gh <= p.MaxTiles && !ratios.Contains((gw, gh)))
                    {
                        ratios.Add((gw, gh));
                    }
                }
            }
        }

        // Python's sorted() is stable; so is OrderBy.
        double aspect = w / h;
        double best = double.PositiveInfinity;
        var grid = (W: 1, H: 1);
        foreach (var r in ratios.OrderBy(r => r.W * r.H))
        {
            double diff = Math.Abs(aspect - (double)r.W / r.H);
            if (diff < best)
            {
                best = diff;
                grid = r;
            }
            else if (diff == best && w * h > 0.5 * p.TileSize * p.TileSize * r.W * r.H)
            {
                grid = r;
            }
        }

        return (sw, sh, grid.W, grid.H);
    }

    /// <summary>
    /// InternVL's tile grid (columns, rows; transformers' GotOcr2 <c>get_optimal_tiled_canvas</c>, OpenGVLab's <c>find_closest_aspect_ratio</c>): among
    /// the grids of <see cref="VisionParameters.MinTiles"/>..<see cref="VisionParameters.MaxTiles"/> tiles, ordered by tile count (columns-major
    /// enumeration before that, sorted stably), the one closest to the image's aspect ratio; a tie goes to the later grid when the image covers more
    /// than half of its area.
    /// </summary>
    internal (int Columns, int Rows) InternVlGrid(int width, int height)
    {
        var grids = new List<(int W, int H)>();
        for (int gw = 1; gw <= p.MaxTiles; gw++)
        {
            for (int gh = 1; gh <= p.MaxTiles; gh++)
            {
                if (gw * gh >= p.MinTiles && gw * gh <= p.MaxTiles)
                {
                    grids.Add((gw, gh));
                }
            }
        }

        double aspect = (double)width / height;
        double area = (double)width * height;
        double best = double.PositiveInfinity;
        var grid = (W: 1, H: 1);
        foreach (var r in grids.OrderBy(r => r.W * r.H))
        {
            double diff = Math.Abs(aspect - (double)r.W / r.H);
            if (diff < best)
            {
                best = diff;
                grid = r;
            }
            else if (diff == best && area > 0.5 * p.TileSize * p.TileSize * r.W * r.H)
            {
                grid = r;
            }
        }

        return grid;
    }

    /// <summary>
    /// InternVL (see <see cref="VisionParameters.InternVlTileLayout"/>): the image resized to its tile grid and cut into tiles, then the thumbnail (the
    /// image resized to one tile); a 1 × 1 grid is the resized image alone.
    /// </summary>
    private PreprocessedImage ProcessInternVl(RgbImage image)
    {
        int T = p.TileSize;
        var (columns, rows) = InternVlGrid(image.Width, image.Height);
        byte[] Resized(int w, int h) => image.Width == w && image.Height == h ? image.Rgb.AsArray() : Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        if (columns * rows == 1)
        {
            return PatchifyTiles(Normalize(Resized(T, T)), [], 0, 0);
        }

        var grid = Resized(columns * T, rows * T);
        var tiles = new List<float[]>();
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                var tile = new byte[3 * T * T];
                for (int y = 0; y < T; y++)
                {
                    Array.Copy(grid, 3 * ((r * T + y) * columns * T + c * T), tile, 3 * y * T, 3 * T);
                }

                tiles.Add(Normalize(tile));
            }
        }

        return PatchifyTiles(Normalize(Resized(T, T)), tiles, columns, rows);
    }

    /// <summary>
    /// Llama 4's tile canvas (Llama4ImageProcessor's <c>get_best_fit</c> over <c>find_supported_resolutions</c>): among the grids of at most
    /// <see cref="VisionParameters.MaxTiles"/> tiles (enumerated as the processor does: tile counts from the most down, grouped by aspect ratio), the
    /// one whose limiting scale (the smaller of width and height scale, in float32 as torch) is the smallest enlargement, else the largest
    /// shrinking; ties go to the smallest area. Returns the grid (columns, rows) and the size the image is resized to inside it (aspect preserved,
    /// enlarged at most to one tile side).
    /// </summary>
    internal (int Columns, int Rows, int Width, int Height) Llama4Canvas(int width, int height)
    {
        int T = p.TileSize;
        var byRatio = new List<(double Ratio, List<(int H, int W)> Grids)>();
        for (int chunks = p.MaxTiles; chunks >= 1; chunks--)
        {
            for (int f = 1; f <= chunks; f++)
            {
                if (chunks % f != 0)
                {
                    continue;
                }

                double ratio = (double)f / (chunks / f);
                int k = byRatio.FindIndex(e => e.Ratio == ratio);
                if (k < 0)
                {
                    byRatio.Add((ratio, []));
                    k = byRatio.Count - 1;
                }

                byRatio[k].Grids.Add((f, chunks / f));
            }
        }

        var grids = byRatio.SelectMany(e => e.Grids).ToArray();
        var scales = grids.Select(g => Math.Min((float)(g.W * T) / width, (float)(g.H * T) / height)).ToArray();
        float selected = scales.Any(s => s >= 1f) ? scales.Where(s => s >= 1f).Min() : scales.Where(s => s < 1f).Max();
        var best = grids.Where((_, i) => scales[i] == selected).MinBy(g => g.H * g.W);

        // get_max_res_without_distortion into the canvas, the target enlarged at most to one tile. A target side that comes from the canvas is a
        // torch tensor there (Python's min returns it when it is smaller), so its scale and the scaled side are float32; the others are doubles.
        int targetH = Math.Min(Math.Max(height, T), best.H * T);
        int targetW = Math.Min(Math.Max(width, T), best.W * T);
        bool tensorH = best.H * T < Math.Max(height, T);
        bool tensorW = best.W * T < Math.Max(width, T);
        double scaleW = tensorW ? (float)targetW / width : (double)targetW / width;
        double scaleH = tensorH ? (float)targetH / height : (double)targetH / height;
        bool wSmaller = tensorW || tensorH ? (float)scaleW < (float)scaleH : scaleW < scaleH;
        int newW;
        int newH;
        if (wSmaller)
        {
            newW = targetW;
            newH = Math.Min((int)Math.Floor(tensorW ? height * (float)scaleW : height * scaleW), targetH);
        }
        else
        {
            newH = targetH;
            newW = Math.Min((int)Math.Floor(tensorH ? width * (float)scaleH : width * scaleH), targetW);
        }

        return (best.W, best.H, Math.Max(newW, 1), Math.Max(newH, 1));
    }

    /// <summary>
    /// Llama 4 (see <see cref="VisionParameters.Llama4TileLayout"/>): the image resized into its tile canvas, padded with black on the right and bottom
    /// and cut into tiles, then, with more than one tile, the global view (the image resized to one tile); a 1 × 1 canvas is its tile alone.
    /// </summary>
    private PreprocessedImage ProcessLlama4(RgbImage image)
    {
        int T = p.TileSize;
        var (columns, rows, rw, rh) = Llama4Canvas(image.Width, image.Height);
        byte[] Resized(int w, int h) => image.Width == w && image.Height == h ? image.Rgb.AsArray() : Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        var resized = Resized(rw, rh);
        int cw = columns * T;
        var canvas = new byte[3 * cw * rows * T];
        for (int y = 0; y < rh; y++)
        {
            Array.Copy(resized, 3 * y * rw, canvas, 3 * y * cw, 3 * rw);
        }

        var tiles = new List<float[]>();
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                var tile = new byte[3 * T * T];
                for (int y = 0; y < T; y++)
                {
                    Array.Copy(canvas, 3 * ((r * T + y) * cw + c * T), tile, 3 * y * T, 3 * T);
                }

                tiles.Add(Normalize(tile));
            }
        }

        return columns * rows == 1 ? PatchifyTiles(tiles[0], [], 0, 0) : PatchifyTiles(Normalize(Resized(T, T)), tiles, columns, rows);
    }

    /// <summary>
    /// MiniCPM-V's view sizes (MiniCPMV4_6ImageProcessor, llava-uhd): the overview's size and, for an image of more than one slice, the slice grid
    /// (columns, rows) and the size of the image the slices are cut from; (0, 0) and the overview's size when the image is not sliced.
    /// </summary>
    internal (int Width, int Height, int Columns, int Rows, int RefineWidth, int RefineHeight) MiniCpmVLayout(int width, int height)
    {
        int scale = p.TileSize;
        int divisor = p.PatchSize * p.SpatialMergeSize;
        // ensure_divide: Python round() (half to even), at least one divisor.
        static int Divide(double length, int divisor) => Math.Max((int)Math.Round(length / divisor, MidpointRounding.ToEven) * divisor, divisor);
        (int H, int W) BestResize(double h, double w, bool upscale)
        {
            if (h * w > (double)scale * scale || upscale)
            {
                double aspect = w / h;
                h = (int)(scale / Math.Sqrt(aspect));
                w = (int)(h * aspect);
            }

            return (Divide(h, divisor), Divide(w, divisor));
        }

        // get_sliced_grid: among multiple − 1, multiple and multiple + 1 slices (multiple = ⌈area / scale²⌉, at most max_slice_nums), the grid whose
        // log aspect ratio is closest to the image's; a tie goes to more rows.
        double logRatio = Math.Log((double)width / height);
        int multiple = Math.Min((int)Math.Ceiling((double)width * height / ((double)scale * scale)), p.MaxTiles);
        int rows = 0;
        int columns = 0;
        if (multiple > 1)
        {
            rows = 1;
            columns = 1;
            double best = double.PositiveInfinity;
            foreach (int n in new[] { multiple - 1, multiple, multiple + 1 })
            {
                if (n == 1 || n > p.MaxTiles)
                {
                    continue;
                }

                for (int r = 1; r <= n; r++)
                {
                    if (n % r != 0)
                    {
                        continue;
                    }

                    double error = Math.Abs(logRatio - Math.Log((double)(n / r) / r));
                    if (error < best || (error == best && r > rows))
                    {
                        best = error;
                        rows = r;
                        columns = n / r;
                    }
                }
            }
        }

        var (oh, ow) = BestResize(height, width, upscale: rows == 0);
        if (rows == 0)
        {
            return (ow, oh, 0, 0, ow, oh);
        }

        // get_refine_size: the image rounded to whole grid cells, one cell resized like a view (enlarged too), times the grid.
        int refineW = Divide(width, columns);
        int refineH = Divide(height, rows);
        var (ch, cw) = BestResize((double)refineH / rows, (double)refineW / columns, upscale: true);
        return (ow, oh, columns, rows, cw * columns, ch * rows);
    }

    /// <summary>
    /// MiniCPM-V (see <see cref="VisionParameters.MiniCpmVTileLayout"/>): the overview (the image resized), then, for a sliced image, the slices cut in
    /// raster order from the image resized to the slice grid.
    /// </summary>
    private PreprocessedImage ProcessMiniCpmV(RgbImage image)
    {
        var (ow, oh, columns, rows, rw, rh) = MiniCpmVLayout(image.Width, image.Height);
        byte[] Resized(int w, int h) => image.Width == w && image.Height == h ? image.Rgb.AsArray() : Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        var views = new List<(float[], int, int)> { (Normalize(Resized(ow, oh)), ow, oh) };
        if (columns > 0)
        {
            var refined = Resized(rw, rh);
            int sw = rw / columns;
            int sh = rh / rows;
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < columns; c++)
                {
                    var slice = new byte[3 * sw * sh];
                    for (int y = 0; y < sh; y++)
                    {
                        Array.Copy(refined, 3 * ((r * sh + y) * rw + c * sw), slice, 3 * y * sw, 3 * sw);
                    }

                    views.Add((Normalize(slice), sw, sh));
                }
            }
        }

        return PatchifyViews(views, columns, rows);
    }

    /// <summary>LFM2-VL (see <see cref="VisionParameters.Lfm2TileLayout"/>): one smart-resized view, or the tiles of a grid and the thumbnail.</summary>
    private PreprocessedImage ProcessLfm2(RgbImage image)
    {
        int T = p.TileSize;
        var (sw, sh, columns, rows) = Lfm2Layout(image.Width, image.Height);
        byte[] Resized(int w, int h) => image.Width == w && image.Height == h ? image.Rgb.AsArray() : Resize(image.Rgb.AsArray(), image.Width, image.Height, w, h, p.ResizeFilter, ImageReference);
        if (columns == 0)
        {
            return PatchifyViews([(Normalize(Resized(sw, sh)), sw, sh)], 0, 0);
        }

        var grid = Resized(columns * T, rows * T);
        var views = new List<(float[], int, int)>();
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                var tile = new byte[3 * T * T];
                for (int y = 0; y < T; y++)
                {
                    Array.Copy(grid, 3 * ((r * T + y) * columns * T + c * T), tile, 3 * y * T, 3 * T);
                }

                views.Add((Normalize(tile), T, T));
            }
        }

        if (p.UseThumbnail)
        {
            views.Add((Normalize(Resized(sw, sh)), sw, sh));
        }

        return PatchifyViews(views, columns, rows);
    }

    /// <summary>
    /// The encoder input of a tower that encodes several views of their own sizes (LFM2-VL: the tiles of a <paramref name="columns"/> ×
    /// <paramref name="rows"/> grid in raster order, none: 0 × 0, then the thumbnail; MiniCPM-V: the overview, then the slices of that grid): normalized
    /// interleaved RGB views, each patchified on its own
    /// (positions and position weights of its own grid) and one attention window. The output rows are the views' in order; as the views differ in
    /// size, the grids are reported as one column (<see cref="PreprocessedImage.GridHeight"/> = patches, <see cref="PreprocessedImage.MergedHeight"/>
    /// = output rows) and <see cref="PreprocessedImage.Width"/> / <see cref="PreprocessedImage.Height"/> are the tile grid's (or the single view's) size.
    /// </summary>
    internal PreprocessedImage PatchifyViews(IReadOnlyList<(float[] Rgb, int Width, int Height)> views, int columns, int rows)
    {
        var patched = views.Select(v => Patchify(v.Rgb, v.Width, v.Height)).ToArray();
        int total = patched.Sum(v => v.PatchCount);
        var (spans, trunkOrder, patchRows) = ViewWindows([.. patched.Select(v => v.PatchCount)]);
        var (vitSpans, mergedSpans) = VitMergerWindows(spans);
        var (queries, resamplerSpans) = ResamplerRows([.. patched.Select(v => v.PatchCount)]);

        return new PreprocessedImage
        {
            Width = columns > 0 ? columns * p.TileSize : views[0].Width, Height = rows > 0 ? rows * p.TileSize : views[0].Height,
            GridHeight = total, GridWidth = 1, MergedHeight = total / p.MergeUnit, MergedWidth = 1,
            Patches = [.. patched.SelectMany(v => v.Patches)], Positions = [.. patched.SelectMany(v => v.Positions)],
            EmbeddingIndex = [.. patched.SelectMany(v => v.EmbeddingIndex)], EmbeddingWeight = [.. patched.SelectMany(v => v.EmbeddingWeight)],
            WindowSpans = spans, TrunkOrder = trunkOrder, PatchRows = patchRows, TileColumns = columns, TileRows = rows,
            VitMergerSpans = vitSpans, MergedWindowSpans = mergedSpans, ResamplerQueries = queries, ResamplerSpans = resamplerSpans,
            ViewGrids = [.. views.SelectMany(v => new[] { v.Height / (p.PatchSize * p.SpatialMergeSize), v.Width / (p.PatchSize * p.SpatialMergeSize) })],
        };
    }

    /// <summary>
    /// The output rows of a perceiver resampler (<see cref="VisionParameters.ResamplerQueries"/>; both empty without one): per view of
    /// <paramref name="viewPatches"/> patches (views one after the other), one row per learned query, each attending to its view's patches.
    /// </summary>
    private (int[] Queries, int[] Spans) ResamplerRows(int[] viewPatches)
    {
        int q = p.ResamplerQueries;
        if (q <= 0)
        {
            return ([], []);
        }

        var queries = new int[viewPatches.Length * q];
        var spans = new int[queries.Length * 2];
        int first = 0;
        for (int v = 0; v < viewPatches.Length; v++)
        {
            for (int i = 0; i < q; i++)
            {
                int r = v * q + i;
                queries[r] = i;
                spans[r * 2] = first;
                spans[r * 2 + 1] = viewPatches[v];
            }

            first += viewPatches[v];
        }

        return (queries, spans);
    }

    /// <summary>
    /// The ViT merger's attention windows (<see cref="VisionParameters.VitMergerLayer"/>; both empty without one) from the views' window spans over the
    /// patches: every 2×2 window of patches (4 consecutive patches) and, for the merged rows (a quarter of the patches), each row's view.
    /// </summary>
    private (int[] VitSpans, int[] MergedSpans) VitMergerWindows(int[] viewSpans)
    {
        if (p.VitMergerLayer < 0)
        {
            return ([], []);
        }

        int n = viewSpans.Length / 2;
        var vit = new int[n * 2];
        var merged = new int[n / 4 * 2];
        for (int i = 0; i < n; i++)
        {
            vit[i * 2] = i / 4 * 4;
            vit[i * 2 + 1] = 4;
        }

        for (int i = 0; i < n / 4; i++)
        {
            merged[i * 2] = viewSpans[i * 8] / 4;
            merged[i * 2 + 1] = viewSpans[i * 8 + 1] / 4;
        }

        return (vit, merged);
    }

    /// <summary>
    /// One attention window per view of <paramref name="viewPatches"/> patches (views one after the other): the window spans over the trunk rows and,
    /// for a tower with a class token, the trunk order (each view's class row, then its patches) and the patches' trunk rows (both empty otherwise).
    /// </summary>
    private (int[] Spans, int[] TrunkOrder, int[] PatchRows) ViewWindows(int[] viewPatches)
    {
        int extra = p.ClassToken ? 1 : 0;
        int patches = viewPatches.Sum();
        int trunk = patches + extra * viewPatches.Length;
        var spans = new int[trunk * 2];
        var order = new int[extra > 0 ? trunk : 0];
        var patchRows = new int[extra > 0 ? patches : 0];
        int first = 0;
        int patch = 0;
        foreach (int n in viewPatches)
        {
            int rows = n + extra;
            for (int i = 0; i < rows; i++)
            {
                spans[(first + i) * 2] = first;
                spans[(first + i) * 2 + 1] = rows;
            }

            if (extra > 0)
            {
                // The class row (row `patches` of [patches | class row]) first, as the reference prepends it.
                order[first] = patches;
                for (int i = 0; i < n; i++)
                {
                    order[first + 1 + i] = patch + i;
                    patchRows[patch + i] = first + 1 + i;
                }
            }

            first += rows;
            patch += n;
        }

        return (spans, order, patchRows);
    }

    /// <summary>
    /// The encoder input of a tiled tower from normalized interleaved RGB views of tile size: the tiles of a <paramref name="columns"/> ×
    /// <paramref name="rows"/> grid in raster order (none: 0 × 0), then the overview. Each view is patchified on its own and is one attention
    /// window; <see cref="PreprocessedImage.GridHeight"/> stacks the views' patch grids and <see cref="PreprocessedImage.MergedHeight"/> their
    /// merged grids, so the output rows are the views' in order.
    /// </summary>
    internal PreprocessedImage PatchifyTiles(float[] overview, IReadOnlyList<float[]> tiles, int columns, int rows)
    {
        int T = p.TileSize;
        if (tiles.Count != columns * rows || overview.Length != 3 * T * T || tiles.Any(t => t.Length != 3 * T * T))
        {
            throw new ArgumentException($"Tiled image: expected {columns}x{rows} tiles and an overview of {T}x{T} pixels.");
        }

        var views = tiles.Select(t => Patchify(t, T, T)).Append(Patchify(overview, T, T)).ToArray();
        var (spans, trunkOrder, patchRows) = ViewWindows([.. views.Select(v => v.PatchCount)]);

        var first = views[0];
        return new PreprocessedImage
        {
            Width = columns > 0 ? columns * T : T, Height = rows > 0 ? rows * T : T,
            GridHeight = first.GridHeight * views.Length, GridWidth = first.GridWidth,
            MergedHeight = first.MergedHeight * views.Length, MergedWidth = first.MergedWidth,
            Patches = [.. views.SelectMany(v => v.Patches)], Positions = [.. views.SelectMany(v => v.Positions)],
            EmbeddingIndex = [.. views.SelectMany(v => v.EmbeddingIndex)], EmbeddingWeight = [.. views.SelectMany(v => v.EmbeddingWeight)],
            WindowSpans = spans, TrunkOrder = trunkOrder, PatchRows = patchRows, TileColumns = columns, TileRows = rows,
        };
    }

    /// <summary>
    /// Patchifies an already normalized image (interleaved RGB floats, width and height multiples of patch_size·merge_size)
    /// into the encoder inputs; what <see cref="Process"/> does after resizing and normalizing.
    /// </summary>
    internal PreprocessedImage Patchify(float[] rgb, int tw, int th) => Patchify([rgb], tw, th);

    /// <summary>
    /// <see cref="Patchify(float[], int, int)"/> of a group of frames: temporal patch frame t comes from <paramref name="frames"/>[t] (the last one repeated
    /// when there are fewer; a still image is one frame).
    /// </summary>
    internal PreprocessedImage Patchify(float[][] frames, int tw, int th)
    {
        var rgb = frames[0];
        int ps = p.PatchSize;
        int m = p.SpatialMergeSize;
        int tp = p.TemporalPatchSize;
        int gh = th / ps;
        int gw = tw / ps;
        int n = gh * gw;
        int k = p.PatchDim;
        if (th % (ps * m) != 0 || tw % (ps * m) != 0 || frames.Any(f => f.Length != 3 * tw * th))
        {
            throw new ArgumentException($"Image {tw}x{th} does not fit patch_size {ps} x spatial_merge_size {m}.");
        }

        var patches = new float[checked(n * k)];
        var positions = new int[n * 2];
        var (units, spans, order) = MergeUnitOrder(gh / m, gw / m);
        int unitPatches = m * m;
        bool nested = p.VitMergerLayer >= 0;
        for (int u = 0; u < units.Length; u++)
        {
            int br = units[u] / (gw / m);
            int bc = units[u] % (gw / m);
            for (int j = 0; j < unitPatches; j++)
            {
                // Raster order inside the merge window; with a ViT merger by its 2×2 windows (in raster order), raster order inside each.
                int ir = nested ? j / 4 / (m / 2) * 2 + j % 4 / 2 : j / m;
                int ic = nested ? j / 4 % (m / 2) * 2 + j % 2 : j % m;
                int idx = u * unitPatches + j;
                int row = br * m + ir;
                int col = bc * m + ic;
                positions[idx * 2] = row;
                positions[idx * 2 + 1] = col;
                var dst = patches.AsSpan(checked(idx * k), k);
                int o = 0;
                for (int c = 0; c < 3; c++)
                {
                    for (int t = 0; t < tp; t++)
                    {
                        var frame = frames[Math.Min(t, frames.Length - 1)];
                        for (int y = 0; y < ps; y++)
                        {
                            int src = ((row * ps + y) * tw + col * ps) * 3 + c;
                            for (int x = 0; x < ps; x++, src += 3)
                            {
                                dst[o++] = frame[src];
                            }
                        }
                    }
                }
            }
        }

        var patchSpans = Array.Empty<int>();
        if (spans.Length > 0)
        {
            patchSpans = new int[n * 2];
            for (int u = 0; u < units.Length; u++)
            {
                for (int j = 0; j < unitPatches; j++)
                {
                    patchSpans[(u * unitPatches + j) * 2] = spans[u * 2] * unitPatches;
                    patchSpans[(u * unitPatches + j) * 2 + 1] = spans[u * 2 + 1] * unitPatches;
                }
            }
        }

        var (ei, ew) = PositionTaps(positions, gh, gw);
        // An untiled tower with a class row in its trunk (Inkling 2): one view, the class row first (tiled towers set the views' order themselves).
        int[] trunkOrder = [];
        int[] patchRows = [];
        if (p.ClassRowPerView && p.TileSize == 0)
        {
            (_, trunkOrder, patchRows) = ViewWindows([n]);
        }
        return new PreprocessedImage
        {
            Width = tw, Height = th, GridHeight = gh, GridWidth = gw, MergedHeight = gh / m, MergedWidth = gw / m,
            Patches = patches, Positions = positions, EmbeddingIndex = ei, EmbeddingWeight = ew, WindowSpans = patchSpans, WindowOrder = order,
            Layout = OutputLayout(gh / m, gw / m), ConvNeighbors = ConvNeighbors(positions, gh, gw), TrunkOrder = trunkOrder, PatchRows = patchRows,
        };
    }

    /// <summary>
    /// Towers with convolution layers (else empty): per patch, the rows of the patches under the k×k kernel centred on it, taps in raster order, the
    /// patch count for a tap outside the gh × gw grid (<see cref="VisionParameters.ConvNeighborsInput"/>).
    /// </summary>
    private int[] ConvNeighbors(int[] positions, int gh, int gw)
    {
        if (p.ConvLayers.Length == 0)
        {
            return [];
        }

        int n = positions.Length / 2;
        int k = p.ConvKernelSize;
        int r = k / 2;
        var rowOf = new int[gh * gw];
        for (int i = 0; i < n; i++)
        {
            rowOf[positions[2 * i] * gw + positions[2 * i + 1]] = i;
        }

        var neighbors = new int[n * k * k];
        for (int i = 0; i < n; i++)
        {
            int row = positions[2 * i];
            int col = positions[2 * i + 1];
            for (int dy = -r; dy <= r; dy++)
            {
                for (int dx = -r; dx <= r; dx++)
                {
                    int y = row + dy;
                    int x = col + dx;
                    neighbors[i * k * k + (dy + r) * k + dx + r] = y >= 0 && y < gh && x >= 0 && x < gw ? rowOf[y * gw + x] : n;
                }
            }
        }

        return neighbors;
    }

    /// <summary>
    /// The output rows of a tower with row separators or boundary rows (else empty), as rows of the table
    /// [merged rows | class row | separator | begin | end]: begin, each row of merged tokens followed by the separator (not the last one without
    /// <see cref="VisionParameters.RowSeparatorAfterLast"/>), end (the class row is not output).
    /// </summary>
    private int[] OutputLayout(int mh, int mw)
    {
        if (!p.HasLayout)
        {
            return [];
        }

        int merged = mh * mw;
        int separator = merged + (p.ClassToken ? 1 : 0);
        int begin = separator + (p.RowSeparator ? 1 : 0);
        var layout = new List<int>(p.OutputTokenCount(mh, mw));
        if (p.ImageBoundary)
        {
            layout.Add(begin);
        }

        for (int r = 0; r < mh; r++)
        {
            for (int c = 0; c < mw; c++)
            {
                layout.Add(r * mw + c);
            }

            if (p.RowSeparator && (p.RowSeparatorAfterLast || r < mh - 1))
            {
                layout.Add(separator);
            }
        }

        if (p.ImageBoundary)
        {
            layout.Add(begin + 1);
        }

        return [.. layout];
    }

    /// <summary>
    /// Order of the merged tokens (merge units) of a mh × mw grid in the patch sequence: raster order, or with windowed attention window by
    /// window (windows in raster order, units in raster order inside each window). Returns the raster index of each sequence slot, with
    /// windows also each slot's window as (first slot, slot count) and, per raster index, its slot; both empty without windows.
    /// </summary>
    private (int[] Units, int[] Spans, int[] Order) MergeUnitOrder(int mh, int mw)
    {
        var units = new int[mh * mw];
        int ws = p.WindowSize;
        if (ws <= 0)
        {
            for (int i = 0; i < units.Length; i++)
            {
                units[i] = i;
            }

            return (units, [], []);
        }

        var spans = new int[units.Length * 2];
        var order = new int[units.Length];
        int slot = 0;
        for (int wy = 0; wy < mh; wy += ws)
        {
            for (int wx = 0; wx < mw; wx += ws)
            {
                int first = slot;
                int count = Math.Min(ws, mh - wy) * Math.Min(ws, mw - wx);
                for (int y = wy; y < Math.Min(wy + ws, mh); y++)
                {
                    for (int x = wx; x < Math.Min(wx + ws, mw); x++, slot++)
                    {
                        units[slot] = y * mw + x;
                        order[y * mw + x] = slot;
                        spans[slot * 2] = first;
                        spans[slot * 2 + 1] = count;
                    }
                }
            }
        }

        return (units, spans, order);
    }

    /// <summary>Taps resampling the learned g×g position grid to the image grid, per patch (<see cref="VisionParameters.PositionInterpolation"/>).</summary>
    private (int[] Index, float[] Weight) PositionTaps(int[] positions, int gh, int gw)
    {
        int n = positions.Length / 2;
        int side = Math.Max(1, p.PositionGridSide);
        int taps = p.PositionTaps;
        int[] index = p.DensePositionWeights ? [] : new int[n * taps];
        var weight = new float[n * taps];
        if (p.PositionEmbeddingCount == 0)
        {
            return (index, weight);
        }

        if (p.AxialPositionEmbedding)
        {
            // Two tables of PositionEmbeddingCount rows, x (the column) first, then y (the row); the embeddings are summed.
            for (int i = 0; i < n; i++)
            {
                index[i * 2] = positions[i * 2 + 1];
                index[i * 2 + 1] = p.PositionEmbeddingCount + positions[i * 2];
                weight[i * 2] = 1f;
                weight[i * 2 + 1] = 1f;
            }

            return (index, weight);
        }


        if (p.PositionInterpolation == VisionParameters.BucketInterpolation)
        {
            // NaViT (transformers' get_vision_nearest_position_ids): patch (r, c) of a gh × gw grid reads entry (⌊side·r/gh⌋, ⌊side·c/gw⌋).
            for (int i = 0; i < n; i++)
            {
                index[i] = side * positions[i * 2] / gh * side + side * positions[i * 2 + 1] / gw;
                weight[i] = 1f;
            }

            return (index, weight);
        }

        if (p.PositionInterpolation == VisionParameters.BucketRowInterpolation)
        {
            // MiniCPM-Llama3-V 2.5's remote code sees each packed view as one row of gh·gw patches: patch i (raster order) reads entry ⌊side·i/(gh·gw)⌋
            // of the grid's first row.
            long count = (long)gh * gw;
            for (int i = 0; i < n; i++)
            {
                index[i] = (int)(side * ((long)positions[i * 2] * gw + positions[i * 2 + 1]) / count);
                weight[i] = 1f;
            }

            return (index, weight);
        }

        if (p.DensePositionWeights)
        {
            // PyTorch's antialiased bilinear resize of the side × side grid to gh × gw (separable: the product of the row and column weights).
            var (rs, rc, rw, rm) = ImageResampling.Coefficients(side, gh, ImageResampleFilter.Bilinear);
            var (cs, cc, cw, cm) = ImageResampling.Coefficients(side, gw, ImageResampleFilter.Bilinear);
            int count = side * side;
            for (int i = 0; i < n; i++)
            {
                int row = positions[i * 2];
                int col = positions[i * 2 + 1];
                for (int a = 0; a < rc[row]; a++)
                {
                    for (int c = 0; c < cc[col]; c++)
                    {
                        weight[(long)i * count + (rs[row] + a) * side + cs[col] + c] = rw[row * rm + a] * cw[col * cm + c];
                    }
                }
            }

            return (index, weight);
        }

        if (taps == 16)
        {
            BicubicTaps(positions, gh, gw, side, index, weight);
            return (index, weight);
        }

        bool halfPixel = p.PositionInterpolation == "bilinear_half_pixel";
        double offset = p.PositionScaleOffset;
        // align_corners: the grid's corners on the image's corner patches; half pixel (PyTorch's resize, align_corners off): source coordinate
        // (pos + 0.5)·side/(count + offset) − 0.5, clamped at 0.
        void Axis(int pos, int count, int side, bool halfPixel, out int i0, out int i1, out float w0, out float w1)
        {
            double f = halfPixel ? Math.Max(0.0, (pos + 0.5) * side / (count + offset) - 0.5) : count > 1 ? pos * (side - 1.0) / (count - 1) : 0;
            i0 = Math.Min((int)Math.Floor(f), side - 1);
            i1 = Math.Min(i0 + 1, side - 1);
            w1 = (float)(f - i0);
            w0 = 1f - w1;
        }
        for (int i = 0; i < n; i++)
        {
            Axis(positions[i * 2], gh, side, halfPixel, out int r0, out int r1, out float wr0, out float wr1);
            Axis(positions[i * 2 + 1], gw, side, halfPixel, out int c0, out int c1, out float wc0, out float wc1);
            index[i * 4 + 0] = r0 * side + c0; weight[i * 4 + 0] = wr0 * wc0;
            index[i * 4 + 1] = r0 * side + c1; weight[i * 4 + 1] = wr0 * wc1;
            index[i * 4 + 2] = r1 * side + c0; weight[i * 4 + 2] = wr1 * wc0;
            index[i * 4 + 3] = r1 * side + c1; weight[i * 4 + 3] = wr1 * wc1;
        }
        return (index, weight);
    }

    /// <summary>
    /// PyTorch's bicubic grid_sample of the patch centres (align_corners off, border padding, A = −0.75): source coordinate
    /// (pos + 0.5)·side/count − 0.5, 4 taps per axis from floor − 1 to floor + 2, each tap clamped to the grid.
    /// </summary>
    private static void BicubicTaps(int[] positions, int gh, int gw, int side, int[] index, float[] weight)
    {
        static double Cubic1(double x, double a) => ((a + 2) * x - (a + 3)) * x * x + 1;          // |x| <= 1
        static double Cubic2(double x, double a) => ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;    // 1 < |x| < 2
        static void Axis(int pos, int count, int side, Span<int> idx, Span<double> w)
        {
            const double A = -0.75;
            double f = (pos + 0.5) * side / count - 0.5;
            int f0 = (int)Math.Floor(f);
            double t = f - f0;
            w[0] = Cubic2(t + 1, A);
            w[1] = Cubic1(t, A);
            w[2] = Cubic1(1 - t, A);
            w[3] = Cubic2(2 - t, A);
            for (int k = 0; k < 4; k++)
            {
                idx[k] = Math.Clamp(f0 - 1 + k, 0, side - 1);
            }
        }

        Span<int> ri = stackalloc int[4];
        Span<int> ci = stackalloc int[4];
        Span<double> rw = stackalloc double[4];
        Span<double> cw = stackalloc double[4];
        int n = positions.Length / 2;
        for (int i = 0; i < n; i++)
        {
            Axis(positions[i * 2], gh, side, ri, rw);
            Axis(positions[i * 2 + 1], gw, side, ci, cw);
            for (int y = 0; y < 4; y++)
            {
                for (int x = 0; x < 4; x++)
                {
                    index[i * 16 + y * 4 + x] = ri[y] * side + ci[x];
                    weight[i * 16 + y * 4 + x] = (float)(rw[y] * cw[x]);
                }
            }
        }
    }

    // ---- antialiased bicubic resize (PIL / torch antialias=True semantics, Keys kernel a = -0.5; see ImageResampling) ----------
    /// <summary>Antialiased bicubic resize of interleaved 8-bit RGB (rounded and clamped to 8 bits like the reference).</summary>
    internal static byte[] ResizeBicubic(byte[] src, int sw, int sh, int dw, int dh) => Resize(src, sw, sh, dw, dh, ImageResampleFilter.Bicubic);

    /// <summary>Antialiased resize of interleaved 8-bit RGB with the bilinear, bicubic or Lanczos filter (rounded and clamped to 8 bits after each pass).</summary>
    /// <remarks>
    /// <paramref name="reference"/>'s arithmetic and pass order bit for bit. Pillow (#1808): coefficients in fixed point with 22 fraction bits,
    /// integer sums from the rounding offset, a pass whose size stays is skipped. Float taps and sums (before #1808) put values within float error
    /// of a .5 boundary one level off (6 of 150,528 values for a 640 x 480 photo to 224², which moved OpenVLA's projector rows by 9e-5).
    /// torchvision (#1846): the same sums over int16 coefficients with a fraction-bit count picked per axis
    /// (<see cref="ImageResampling.Int16Coefficients"/>); against Pillow single values are a level apart either way (618 of 150,528 for 640 x 480
    /// noise to 224² bicubic). <see cref="ImageResampleFilter.BilinearNoAntialias"/> (a torchvision mode, not Pillow's) keeps the float form
    /// whatever the reference.
    /// The horizontal pass runs first (torchvision, Pillow before 11); with <see cref="ImageResizeReference.Pillow"/> the vertical one does when the
    /// height shrinks by more than twice as many pixels as the width, as Pillow 11+ decides (Resample.c). With the 8-bit rounding after each pass the
    /// order shows next to sharp edges (up to ~25 steps).
    /// </remarks>
    internal static byte[] Resize(byte[] src, int sw, int sh, int dw, int dh, ImageResampleFilter filter, ImageResizeReference reference = ImageResizeReference.PillowHorizontalFirst)
    {
        var dst = new byte[(long)dw * dh * 3];
        ResizeInto(src, sw, sh, dw, dh, filter, dst, reference);
        return dst;
    }

    /// <summary>Whether <paramref name="reference"/> runs the vertical pass of a resize first (Pillow 11+'s rule, Resample.c).</summary>
    internal static bool VerticalPassFirst(int sw, int sh, int dw, int dh, ImageResampleFilter filter, ImageResizeReference reference)
        => reference == ImageResizeReference.Pillow && filter != ImageResampleFilter.BilinearNoAntialias && sh - dh > 0 && sh - dh > 2 * (sw - dw) && sw != dw;

    /// <summary>
    /// <see cref="Resize"/> into <paramref name="dst"/> (at least <c>3 · dw · dh</c> bytes; <paramref name="src"/> needs at least <c>3 · sw · sh</c>, so
    /// rented arrays that are longer work). The intermediate pass runs in a pooled buffer.
    /// </summary>
    internal static void ResizeInto(byte[] src, int sw, int sh, int dw, int dh, ImageResampleFilter filter, byte[] dst, ImageResizeReference reference = ImageResizeReference.PillowHorizontalFirst)
    {
        if (VerticalPassFirst(sw, sh, dw, dh, filter, reference))
        {
            // The vertical pass first: the first call's horizontal pass is the identity.
            using var firstPass = BufferPool.Shared.Rent<byte>(checked(sw * dh * 3));
            var array = MemoryArrays.Indexable<byte>(firstPass.Memory);
            ResizeInto(src, sw, sh, sw, dh, filter, array, reference);
            ResizeInto(array, sw, dh, dw, dh, filter, dst, reference);
            return;
        }

        if (filter == ImageResampleFilter.BilinearNoAntialias)
        {
            ResizeFloat(src, sw, sh, dw, dh, filter, dst);
            return;
        }

        // Pillow's 8-bit resampling (libImaging/Resample.c, ImagingResampleHorizontal_8bpc / ImagingResampleVertical_8bpc) and PyTorch's
        // (aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h, ImagingResampleHorizontal / ImagingResampleVertical): fixed-point coefficients,
        // integer sums that start at the rounding offset, then shifted and clamped to 8 bits after each pass. They differ in the coefficients only
        // (22 fraction bits, or int16 with a per-axis count). A pass whose size does not change is skipped, as both do.
        bool horizontal = sw != dw;
        bool vertical = sh != dh;
        if (!horizontal && !vertical)
        {
            Array.Copy(src, dst, (long)dw * dh * 3);
            return;
        }

        bool torchvision = reference == ImageResizeReference.Torchvision;
        if (!vertical)
        {
            ResampleHorizontal8(src, sw, sh, dw, dst);
            return;
        }

        if (!horizontal)
        {
            ResampleVertical8(src, sw, sh, dh, dst);
            return;
        }

        using var tmpBuffer = BufferPool.Shared.Rent<byte>(checked(sh * dw * 3));
        var tmp = MemoryArrays.Indexable<byte>(tmpBuffer.Memory);
        ResampleHorizontal8(src, sw, sh, dw, tmp);
        ResampleVertical8(tmp, dw, sh, dh, dst);

        (int[] Start, int[] Count, int[] Weights, int Max, int Precision) Taps(int inSize, int outSize)
        {
            if (torchvision)
            {
                return ImageResampling.Int16Coefficients(inSize, outSize, filter);
            }

            var (start, count, k, max) = ImageResampling.FixedCoefficients(inSize, outSize, filter);
            return (start, count, k, max, ImageResampling.PillowPrecisionBits);
        }

        void ResampleHorizontal8(byte[] input, int iw, int rows, int ow, byte[] output)
        {
            var (start, count, k, max, precision) = Taps(iw, ow);
            int round = 1 << (precision - 1);
            Parallel.For(0, rows, y =>
            {
                for (int x = 0; x < ow; x++)
                {
                    int r = round;
                    int g = round;
                    int b = round;
                    int s = (y * iw + start[x]) * 3;
                    int kk = x * max;
                    for (int i = 0; i < count[x]; i++, s += 3)
                    {
                        int w = k[kk + i];
                        r += input[s] * w;
                        g += input[s + 1] * w;
                        b += input[s + 2] * w;
                    }

                    int o = (y * ow + x) * 3;
                    output[o] = Clip8(r, precision);
                    output[o + 1] = Clip8(g, precision);
                    output[o + 2] = Clip8(b, precision);
                }
            });
        }

        void ResampleVertical8(byte[] input, int width, int ih, int oh, byte[] output)
        {
            var (start, count, k, max, precision) = Taps(ih, oh);
            int round = 1 << (precision - 1);
            int stride = width * 3;
            Parallel.For(0, oh, y =>
            {
                int kk = y * max;
                int n = count[y];
                int first = start[y] * stride;
                int o = y * stride;
                for (int c = 0; c < stride; c++)
                {
                    int sum = round;
                    int s = first + c;
                    for (int i = 0; i < n; i++, s += stride)
                    {
                        sum += input[s] * k[kk + i];
                    }

                    output[o + c] = Clip8(sum, precision);
                }
            });
        }
    }

    // The sum shifted right by the fraction bits and saturated to 8 bits (Pillow's clip8, PyTorch's srai + packs + packus).
    private static byte Clip8(int v, int precision) => v <= 0 ? (byte)0 : v >= 255 << precision ? (byte)255 : (byte)(v >> precision);

    /// <summary>The float form of <see cref="ResizeInto"/> (float taps and sums, rounded half away from zero and clamped after each pass), for the non-antialiased bilinear filter.</summary>
    private static void ResizeFloat(byte[] src, int sw, int sh, int dw, int dh, ImageResampleFilter filter, byte[] dst)
    {
        var (hs, hc, hw, hm) = ImageResampling.Coefficients(sw, dw, filter);
        var (vs, vc, vw, vm) = ImageResampling.Coefficients(sh, dh, filter);
        // Both passes round and clamp to 8 bits, as PIL (and torchvision's antialiased resize of uint8 images) does; the intermediate clamp
        // matters next to sharp edges, where the kernel overshoots.
        using var tmpBuffer = BufferPool.Shared.Rent<float>(checked(sh * dw * 3));
        var tmp = MemoryArrays.Indexable<float>(tmpBuffer.Memory);
        Parallel.For(0, sh, y =>
        {
            for (int x = 0; x < dw; x++)
            {
                float r = 0;
                float g = 0;
                float b = 0;
                for (int i = 0; i < hc[x]; i++)
                {
                    float w = hw[x * hm + i];
                    int s = (y * sw + hs[x] + i) * 3;
                    r += src[s] * w;
                    g += src[s + 1] * w;
                    b += src[s + 2] * w;
                }
                int o = (y * dw + x) * 3;
                tmp[o] = Clamp8(r);
                tmp[o + 1] = Clamp8(g);
                tmp[o + 2] = Clamp8(b);
            }
        });
        Parallel.For(0, dh, y =>
        {
            for (int x = 0; x < dw; x++)
            {
                float r = 0;
                float g = 0;
                float b = 0;
                for (int i = 0; i < vc[y]; i++)
                {
                    float w = vw[y * vm + i];
                    int s = ((vs[y] + i) * dw + x) * 3;
                    r += tmp[s] * w;
                    g += tmp[s + 1] * w;
                    b += tmp[s + 2] * w;
                }
                int o = (y * dw + x) * 3;
                dst[o] = Clamp8(r);
                dst[o + 1] = Clamp8(g);
                dst[o + 2] = Clamp8(b);
            }
        });
    }

    private static byte Clamp8(float v) => (byte)Math.Clamp((int)MathF.Round(v, MidpointRounding.AwayFromZero), 0, 255);
}
