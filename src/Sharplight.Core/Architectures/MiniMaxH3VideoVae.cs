using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// The host side of the MiniMax H3 video VAE, as diffusers' <c>AutoencoderKLMiniMaxH3</c> and the MiniMax H3 pipeline do it around the
/// per-tile graphs of <see cref="MiniMaxH3VideoVaeGraphBuilder"/>: spatial tiles (tile size, overlaps widened in whole latent pixels
/// so the tiles cover the frame exactly, linear blends), temporal chunks (encoding: clips of 17 frames, the last one padded with the
/// last frame, 3 trailing latent frames dropped; decoding: chunks of 5 latent frames plus the 2 that overlap the next chunk, the
/// overlapping pixel frames cross-faded), the conditioning latents of keyframes and references (posterior sample, f16 rounding,
/// normalization) and their transformer rows.
/// </summary>
/// <remarks>
/// Tensors are flat f32 arrays in the graphs' layouts: pixels [3, F, H, W] in [0, 1], moments [2C, T, h, w], latents [C, T, h, w] in the
/// transformer's normalized space, decoded frames [F, 3, H, W].
/// </remarks>
internal static class MiniMaxH3VideoVae
{
    /// <summary>
    /// Encodes one tile: pixels [3, frames, height, width] → moments [2C, T, height / s, width / s] (<see cref="VideoDiffusionGraphs.VaeEncodeFrame"/>
    /// for one frame, <see cref="VideoDiffusionGraphs.VaeEncodeClip"/> for a clip).
    /// </summary>
    public delegate float[] EncodeTile(float[] pixels, int frames, int height, int width);

    /// <summary>Decodes one tile: latents [C, frames, height, width] → frames [frames · pt, 3, height · s, width · s] (<see cref="VideoDiffusionGraphs.VaeDecodeClip"/>).</summary>
    public delegate float[] DecodeTile(float[] latent, int frames, int height, int width);

    /// <summary>Latent frames one decoder call takes: a chunk plus the latent frames that overlap the next one (5 + 2).</summary>
    /// <param name="hp">The VAE hyper-parameters.</param>
    public static int DecodeLatentFrames(MiniMaxH3VideoVaeHyperParameters hp) => TokensPerChunk(hp) + TokenOverlap(hp);

    /// <summary>The tile size the graphs are built for along an axis of <paramref name="length"/> pixels.</summary>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="length">Frame height or width in pixels.</param>
    public static int TileLength(MiniMaxH3VideoVaeHyperParameters hp, int length) => Math.Min(hp.TileSize, length);

    /// <summary>
    /// Lays tiles of <paramref name="tile"/> pixels over <paramref name="length"/>: the fewest tiles whose overlaps are all at least
    /// <paramref name="minOverlap"/>, the slack spread round-robin over the overlaps in steps of <paramref name="ratio"/> pixels (diffusers' <c>_split_tiles</c>).
    /// </summary>
    /// <returns>The tile starts, the tile size and the overlaps between neighbouring tiles.</returns>
    public static (int[] Starts, int Size, int[] Overlaps) SplitTiles(int length, int tile, int minOverlap, int ratio)
    {
        if (tile >= length)
        {
            return ([0], length, []);
        }

        int count = (length + tile - 1) / tile;
        while ((tile * count) - (minOverlap * (count - 1)) - length < 0)
        {
            count++;
        }

        var overlaps = Enumerable.Repeat(minOverlap, count - 1).ToArray();
        int remaining = (tile * count) - overlaps.Sum() - length;
        for (int i = 0; i < remaining / ratio; i++)
        {
            overlaps[i % (count - 1)] += ratio;
        }

        var starts = new int[count];
        for (int i = 1; i < count; i++)
        {
            starts[i] = starts[i - 1] + tile - overlaps[i - 1];
        }

        return (starts, tile, overlaps);
    }

    /// <summary>Latent frames the encoder makes of a clip of <paramref name="frames"/> frames (one causal stride-2 step per temporal level).</summary>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="frames">Frames of the clip.</param>
    public static int EncodedFrames(MiniMaxH3VideoVaeHyperParameters hp, int frames)
    {
        foreach (int stride in hp.TemporalFactors.Where(s => s > 1))
        {
            frames = ((frames - 1) / stride) + 1;
        }

        return frames;
    }

    /// <summary>
    /// Encodes pixels [3, F, H, W] in [0, 1] into the posterior moments [2C, T, H / s, W / s]: one frame on its own (a keyframe or a
    /// reference picture: T = 1), a video in clips (17n + 5 frames → 5n + 2 latent frames).
    /// </summary>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="pixels">The pixels.</param>
    /// <param name="frames">F.</param>
    /// <param name="height">H, a multiple of the spatial compression.</param>
    /// <param name="width">W, a multiple of the spatial compression.</param>
    /// <param name="encode">Runs the encoder graph of one tile.</param>
    public static float[] Encode(MiniMaxH3VideoVaeHyperParameters hp, float[] pixels, int frames, int height, int width, EncodeTile encode)
    {
        ArgumentNullException.ThrowIfNull(hp);
        ArgumentNullException.ThrowIfNull(pixels);
        ArgumentNullException.ThrowIfNull(encode);
        int s = hp.SpatialDownscale;
        if (height % s != 0 || width % s != 0)
        {
            throw new ArgumentException($"The MiniMax H3 video VAE encodes frames whose sides are multiples of {s} pixels, not {width}x{height}.");
        }

        var video = new FrameBlock(pixels, 3, frames, height, width);
        if (frames == 1)
        {
            return EncodeClip(hp, video, encode).Data;
        }

        int clip = hp.ClipLength;
        int padded = (frames + clip - 1) / clip * clip;
        if (padded != frames)
        {
            var last = video.Slice(1, frames - 1, 1);
            video = FrameBlock.Concat(1, [video, .. Enumerable.Repeat(last, padded - frames)]);
        }

        var parts = new List<FrameBlock>();
        for (int start = 0; start < padded; start += clip)
        {
            parts.Add(EncodeClip(hp, video.Slice(1, start, clip), encode));
        }

        var moments = FrameBlock.Concat(1, parts);
        return hp.TokenDrop > 0 ? moments.Slice(1, 0, moments.D1 - hp.TokenDrop).Data : moments.Data;
    }

    /// <summary>
    /// Decodes latents [C, T, h, w] (the transformer's normalized space) into frames [F, 3, h · s, w · s] in [0, 1]: chunks of
    /// <see cref="DecodeLatentFrames"/> latent frames, spatially tiled, the overlapping frames of consecutive chunks cross-faded,
    /// clamped at the end (5n + 2 latent frames → 17n + 5 frames).
    /// </summary>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="latent">The latents.</param>
    /// <param name="frames">T.</param>
    /// <param name="height">h.</param>
    /// <param name="width">w.</param>
    /// <param name="decode">Runs the decoder graph of one tile.</param>
    public static float[] Decode(MiniMaxH3VideoVaeHyperParameters hp, float[] latent, int frames, int height, int width, DecodeTile decode)
    {
        ArgumentNullException.ThrowIfNull(hp);
        ArgumentNullException.ThrowIfNull(latent);
        ArgumentNullException.ThrowIfNull(decode);
        int perChunk = TokensPerChunk(hp);
        int tokenOverlap = TokenOverlap(hp);
        int ratio = hp.TemporalDownscale;
        int prePadding = Mod(-hp.ClipLength, ratio);
        int frameOverlap = Math.Max((tokenOverlap * ratio) - prePadding, 0);
        int chunkFrames = perChunk * ratio;
        int drop = hp.TokenDrop;
        int tokens = frames + drop;
        int padTokens = Mod(-tokens, perChunk);
        int chunks = ((tokens + padTokens) / perChunk) - (drop > 0 ? 1 : 0);
        if (chunks <= 0)
        {
            throw new ArgumentException($"The MiniMax H3 video VAE decodes more than {perChunk - drop} latent frames, not {frames}.");
        }

        var z = new FrameBlock(latent, hp.LatentChannels, frames, height, width);
        if (padTokens > 0)
        {
            z = FrameBlock.Concat(1, [z, .. Enumerable.Repeat(z.Slice(1, frames - 1, 1), padTokens)]);
        }

        var decoded = new List<FrameBlock>();
        FrameBlock? overlap = null;
        for (int i = 0; i < chunks; i++)
        {
            int start = i * perChunk;
            var clip = DecodeClip(hp, z.Slice(1, start, Math.Min(perChunk + tokenOverlap, z.D1 - start)), decode);
            for (int j = 0; j <= (drop > 0 ? 1 : 0); j++)
            {
                int frameStart = j * chunkFrames;
                var chunk = clip.Slice(0, frameStart, Math.Min(chunkFrames, clip.D0 - frameStart));
                chunk = chunk.Slice(0, prePadding, chunk.D0 - prePadding);
                if (j == 0)
                {
                    decoded.Add(overlap is null ? chunk : FrameBlock.Blend(overlap, chunk, frameOverlap, 0));
                }
                else
                {
                    overlap = chunk;
                }
            }
        }

        if (overlap is not null)
        {
            decoded.Add(overlap);
        }

        var video = FrameBlock.Concat(0, decoded);
        if (padTokens > 0)
        {
            int tail = hp.ClipLength % ratio;
            int padFrames = 0;
            for (int k = 0; k < padTokens; k++)
            {
                padFrames += tail != 0 && (frames + k) % perChunk == 0 ? tail : ratio;
            }

            video = video.Slice(0, 0, video.D0 - padFrames);
        }

        var result = video.Data;
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = Math.Clamp(result[i], 0f, 1f);
        }

        return result;
    }

    /// <summary>
    /// The conditioning latents of an encoded keyframe or reference [C, T, h, w], as the pipeline makes them (<c>encode_vae_condition</c>):
    /// the posterior sampled with <paramref name="noise"/> (mean + exp(½ · clamp(log-variance, −30, 20)) · noise), rounded to f16,
    /// normalized ((latent − mean) / std per channel).
    /// </summary>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="moments">The moments [2C, T, h, w].</param>
    /// <param name="noise">Standard normal noise [C, T, h, w] (the reference draws it with torch's generator seeded with 42).</param>
    public static float[] Condition(MiniMaxH3VideoVaeHyperParameters hp, ReadOnlySpan<float> moments, ReadOnlySpan<float> noise)
    {
        ArgumentNullException.ThrowIfNull(hp);
        int c = hp.LatentChannels;
        int perChannel = moments.Length / (2 * c);
        if (noise.Length != c * perChannel)
        {
            throw new ArgumentException($"The noise has {noise.Length} values; the moments need {c * perChannel}.", nameof(noise));
        }

        var latent = new float[c * perChannel];
        for (int channel = 0; channel < c; channel++)
        {
            for (int i = 0; i < perChannel; i++)
            {
                int at = (channel * perChannel) + i;
                float logVariance = Math.Clamp(moments[((c + channel) * perChannel) + i], -30f, 20f);
                float sample = moments[at] + (MathF.Exp(0.5f * logVariance) * noise[at]);
                latent[at] = ((float)(Half)sample - hp.LatentsMean[channel]) / hp.LatentsStd[channel];
            }
        }

        return latent;
    }

    /// <summary>
    /// Latents [C, T, h, w] as the transformer's rows (<see cref="VideoDiffusionGraphs.ConditionRows"/>): [T · h/p · w/p, C · p · p] in
    /// (frame, row, column) order, features (channel, row in patch, column in patch).
    /// </summary>
    /// <param name="latent">The latents.</param>
    /// <param name="channels">C.</param>
    /// <param name="frames">T.</param>
    /// <param name="height">h, a multiple of <paramref name="patch"/>.</param>
    /// <param name="width">w, a multiple of <paramref name="patch"/>.</param>
    /// <param name="patch">The transformer's spatial patch size (2).</param>
    public static float[] ConditionRows(ReadOnlySpan<float> latent, int channels, int frames, int height, int width, int patch)
    {
        int rows = height / patch;
        int columns = width / patch;
        int features = channels * patch * patch;
        var result = new float[frames * rows * columns * features];
        int at = 0;
        for (int t = 0; t < frames; t++)
        {
            for (int r = 0; r < rows; r++)
            {
                for (int q = 0; q < columns; q++)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        for (int y = 0; y < patch; y++)
                        {
                            for (int x = 0; x < patch; x++)
                            {
                                result[at++] = latent[(((((c * frames) + t) * height) + (r * patch) + y) * width) + (q * patch) + x];
                            }
                        }
                    }
                }
            }
        }

        return result;
    }

    private static int TokensPerChunk(MiniMaxH3VideoVaeHyperParameters hp) => (hp.ClipLength + hp.TemporalDownscale - 1) / hp.TemporalDownscale;

    private static int TokenOverlap(MiniMaxH3VideoVaeHyperParameters hp) => Mod(-hp.TokenDrop, TokensPerChunk(hp));

    private static int Mod(int value, int modulus) => ((value % modulus) + modulus) % modulus;

    /// <summary>One clip [3, f, H, W] → moments [2C, t, h, w], spatially tiled (overlaps blended in latent pixels).</summary>
    private static FrameBlock EncodeClip(MiniMaxH3VideoVaeHyperParameters hp, FrameBlock clip, EncodeTile encode)
    {
        int s = hp.SpatialDownscale;
        int frames = clip.D1;
        var (ys, tileHeight, yOverlaps) = SplitTiles(clip.D2, hp.TileSize, hp.TileOverlap, s);
        var (xs, tileWidth, xOverlaps) = SplitTiles(clip.D3, hp.TileSize, hp.TileOverlap, s);
        int latentFrames = EncodedFrames(hp, frames);
        var tiles = new FrameBlock[ys.Length][];
        for (int i = 0; i < ys.Length; i++)
        {
            tiles[i] = new FrameBlock[xs.Length];
            for (int j = 0; j < xs.Length; j++)
            {
                var pixels = clip.Slice(2, ys[i], tileHeight).Slice(3, xs[j], tileWidth);
                tiles[i][j] = new FrameBlock(encode(pixels.Data, frames, tileHeight, tileWidth), 2 * hp.LatentChannels, latentFrames, tileHeight / s, tileWidth / s);
            }
        }

        return Stitch(tiles, [.. yOverlaps.Select(o => o / s)], [.. xOverlaps.Select(o => o / s)]);
    }

    /// <summary>One chunk of latents [C, t, h, w] → frames [t · pt, 3, H, W], spatially tiled (overlaps blended in pixels).</summary>
    private static FrameBlock DecodeClip(MiniMaxH3VideoVaeHyperParameters hp, FrameBlock latent, DecodeTile decode)
    {
        int s = hp.SpatialDownscale;
        var (ys, tileHeight, yOverlaps) = SplitTiles(latent.D2 * s, hp.TileSize, hp.TileOverlap, s);
        var (xs, tileWidth, xOverlaps) = SplitTiles(latent.D3 * s, hp.TileSize, hp.TileOverlap, s);
        int frames = latent.D1;
        var tiles = new FrameBlock[ys.Length][];
        for (int i = 0; i < ys.Length; i++)
        {
            tiles[i] = new FrameBlock[xs.Length];
            for (int j = 0; j < xs.Length; j++)
            {
                var tile = latent.Slice(2, ys[i] / s, tileHeight / s).Slice(3, xs[j] / s, tileWidth / s);
                tiles[i][j] = new FrameBlock(decode(tile.Data, frames, tileHeight / s, tileWidth / s), frames * hp.TemporalDownscale, 3, tileHeight, tileWidth);
            }
        }

        return Stitch(tiles, yOverlaps, xOverlaps);
    }

    /// <summary>Joins tiles [., ., h, w] (diffusers' <c>_stitch_tiles</c>): each tile blended with the original tiles above and to the left, then cut before the next.</summary>
    private static FrameBlock Stitch(FrameBlock[][] tiles, int[] yOverlaps, int[] xOverlaps)
    {
        var rows = new List<FrameBlock>();
        for (int i = 0; i < tiles.Length; i++)
        {
            var row = new List<FrameBlock>();
            for (int j = 0; j < tiles[i].Length; j++)
            {
                var tile = tiles[i][j];
                if (i > 0)
                {
                    tile = FrameBlock.Blend(tiles[i - 1][j], tile, yOverlaps[i - 1], 2);
                }

                if (j > 0)
                {
                    tile = FrameBlock.Blend(tiles[i][j - 1], tile, xOverlaps[j - 1], 3);
                }

                if (i < tiles.Length - 1)
                {
                    tile = tile.Slice(2, 0, tile.D2 - yOverlaps[i]);
                }

                if (j < tiles[i].Length - 1)
                {
                    tile = tile.Slice(3, 0, tile.D3 - xOverlaps[j]);
                }

                row.Add(tile);
            }

            rows.Add(FrameBlock.Concat(3, row));
        }

        return FrameBlock.Concat(2, rows);
    }
}
