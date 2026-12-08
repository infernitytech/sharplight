namespace Sharplight.Architectures;

/// <summary>
/// The packed sequence of a MiniMax H3 request: which rows the denoiser graph gets (<see cref="MiniMaxH3Sequence"/>) and every row's rotary
/// (t, h, w) position. Text rows sit on the time axis at their token index. The media clock continues from there: every reference block
/// (reference checkpoints) advances it — a picture by 1, an audio clip by its latents, a video by the longer of its frames and its
/// soundtrack — and the generated audio and video start where the references end. A latent frame spans 5/3 · (1, 4, 4, 4, 4, 1, …)
/// (the pixel frames it decodes to at 24 frames per second on the audio clock of 40 latents per second); an audio latent spans 1.
/// Spatial positions are aspect-normalized: an axis of n patches spans dimension / √(height · width) of the unit interval around its
/// centre, scaled by 32. Audio rows have no height and sit at the two ends of the width axis, one end per stereo channel. Keyframes
/// (first / last frame checkpoints) are single latent frames on the generated video's grid at the time of its first or last frame.
/// </summary>
internal static class MiniMaxH3Layout
{
    /// <summary>Modality tag of a text row that belongs to the text.</summary>
    public const int TextTag = 1;

    /// <summary>Modality tag of a text row that belongs to a presented picture (a vision row), and of every video row.</summary>
    public const int VideoTag = 0;

    private const double FrameRescale = 5.0 / 3.0;
    private const double SpatialScale = 32;
    private const int Patch = 2;
    private const int AudioChannels = 2;
    private static readonly int[] s_framesPerLatent = [1, 4, 4, 4, 4];

    /// <summary>Pixel frames the video VAE encodes per chunk.</summary>
    public const int FramesPerChunk = 17;

    /// <summary>Latent frames of a chunk.</summary>
    public const int LatentsPerChunk = 5;

    /// <summary>Frames per second of every generated video.</summary>
    public const int FramesPerSecond = 24;

    /// <summary>Audio latents per second and stereo channel.</summary>
    public const int AudioLatentsPerSecond = 40;

    /// <summary>The next frame count of the form 17 · n + 5 the video VAE can decode.</summary>
    /// <param name="frames">The requested frames (positive).</param>
    public static int AlignFrames(int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        int chunks = Math.Max(0, (frames - LatentsPerChunk + FramesPerChunk - 1) / FramesPerChunk);
        return chunks * FramesPerChunk + LatentsPerChunk;
    }

    /// <summary>Latent frames of an aligned frame count: 5 · n + 2.</summary>
    /// <param name="frames">A frame count of the form 17 · n + 5.</param>
    public static int LatentFrames(int frames)
    {
        if (frames < LatentsPerChunk || (frames - LatentsPerChunk) % FramesPerChunk != 0)
        {
            throw new ArgumentException($"MiniMax H3 videos have {FramesPerChunk} · n + {LatentsPerChunk} frames, not {frames}.", nameof(frames));
        }

        return (frames - LatentsPerChunk) / FramesPerChunk * LatentsPerChunk + 2;
    }

    /// <summary>The frames a video of <paramref name="latentFrames"/> latent frames (5 · n + 2) decodes to.</summary>
    /// <param name="latentFrames">Latent frames.</param>
    public static int PixelFrames(int latentFrames)
    {
        if (latentFrames < 2 || (latentFrames - 2) % LatentsPerChunk != 0)
        {
            throw new ArgumentException($"MiniMax H3 videos have {LatentsPerChunk} · n + 2 latent frames, not {latentFrames}.", nameof(latentFrames));
        }

        return (latentFrames - 2) / LatentsPerChunk * FramesPerChunk + LatentsPerChunk;
    }

    /// <summary>Audio latents per stereo channel that cover a video of <paramref name="frames"/> frames.</summary>
    /// <param name="frames">Video frames.</param>
    public static int AudioFrames(int frames) => (int)Math.Round((double)frames / FramesPerSecond * AudioLatentsPerSecond, MidpointRounding.ToEven);

    /// <summary>The rows and positions of a request.</summary>
    /// <param name="textTags">The modality tag of every row of the text conditioning (<see cref="TextTag"/> or <see cref="VideoTag"/>).</param>
    /// <param name="frames">Latent frames of the generated video.</param>
    /// <param name="latentHeight">Latent height of the generated video.</param>
    /// <param name="latentWidth">Latent width of the generated video.</param>
    /// <param name="audioFrames">Audio latents per stereo channel of the generated audio.</param>
    /// <param name="firstFrame">Whether a first-frame keyframe conditions the video.</param>
    /// <param name="lastFrame">Whether a last-frame keyframe conditions the video.</param>
    /// <param name="references">The reference blocks, in request order.</param>
    /// <returns>
    /// The row counts; the positions f32 [rows · 3] in the graph's row order (text, generated video, conditioning video — keyframes, then
    /// reference pictures and videos in request order —, generated audio, conditioning audio in request order); and the order of the
    /// text rows in the graph: the text encoder's row index of every graph row (the rows tagged as text first, then the vision rows).
    /// </returns>
    public static (MiniMaxH3Sequence Sequence, float[] Positions, int[] TextOrder) Build(ReadOnlySpan<int> textTags, int frames, int latentHeight, int latentWidth,
        int audioFrames, bool firstFrame, bool lastFrame, IReadOnlyList<MiniMaxH3Reference> references)
    {
        ArgumentNullException.ThrowIfNull(references);
        int textRows = textTags.Length;
        var textOrder = new int[textRows];
        int next = 0;
        foreach (int tag in (ReadOnlySpan<int>)[TextTag, VideoTag])
        {
            for (int i = 0; i < textRows; i++)
            {
                if ((textTags[i] == VideoTag) == (tag == VideoTag))
                {
                    textOrder[next++] = i;
                }
            }
        }

        int visionRows = 0;
        foreach (int tag in textTags)
        {
            visionRows += tag == VideoTag ? 1 : 0;
        }

        var text = new List<double>(textRows * 3);
        foreach (int index in textOrder)
        {
            Add(text, index, 0, 0);
        }

        var targetGrid = FrameGrid(latentHeight, latentWidth);
        var condition = new List<double>();
        var audioCondition = new List<double>();
        var referenceCondition = new List<double>();
        double clock = textRows;
        foreach (var reference in references)
        {
            switch (reference.Kind)
            {
                case MiniMaxH3ReferenceKind.Image:
                    // A picture takes one integer slot of the clock, whatever a latent frame spans.
                    var pictureGrid = FrameGrid(reference.LatentHeight, reference.LatentWidth);
                    for (int frame = 0; frame < reference.Frames; frame++)
                    {
                        AddFrame(referenceCondition, clock, pictureGrid);
                    }

                    clock += 1;
                    break;
                case MiniMaxH3ReferenceKind.Audio:
                    AddAudio(audioCondition, clock, reference.AudioFrames, targetGrid.Width);
                    clock += reference.AudioFrames;
                    break;
                default:
                    // A video's soundtrack shares its origin and sits at the ends of the video's own width axis.
                    var videoGrid = FrameGrid(reference.LatentHeight, reference.LatentWidth);
                    AddAudio(audioCondition, clock, reference.AudioFrames, videoGrid.Width);
                    AddVideo(referenceCondition, clock, reference.Frames, videoGrid);
                    clock += Math.Max(reference.AudioFrames, Span(reference.Frames));
                    break;
            }
        }

        if (firstFrame)
        {
            AddFrame(condition, clock, targetGrid);
        }

        if (lastFrame)
        {
            AddFrame(condition, clock + Span(frames) - FrameRescale, targetGrid);
        }

        condition.AddRange(referenceCondition);
        var video = new List<double>();
        AddVideo(video, clock, frames, targetGrid);
        var audio = new List<double>();
        AddAudio(audio, clock, audioFrames, targetGrid.Width);

        var sequence = new MiniMaxH3Sequence
        {
            TextRows = textRows,
            VisionRows = visionRows,
            Frames = frames,
            LatentHeight = latentHeight,
            LatentWidth = latentWidth,
            ConditionRows = condition.Count / 3,
            AudioRows = audio.Count / 3,
            AudioConditionRows = audioCondition.Count / 3,
        };
        var positions = new float[sequence.Rows * 3];
        int at = 0;
        foreach (var part in (ReadOnlySpan<List<double>>)[text, video, condition, audio, audioCondition])
        {
            foreach (double value in part)
            {
                positions[at++] = (float)value;
            }
        }

        return (sequence, positions, textOrder);
    }

    /// <summary>The clock a video of <paramref name="frames"/> latent frames spans.</summary>
    private static double Span(int frames)
    {
        double span = 0;
        for (int i = 0; i < frames; i++)
        {
            span += FrameRescale * s_framesPerLatent[i % s_framesPerLatent.Length];
        }

        return span;
    }

    /// <summary>The (h, w) positions of the patch rows of one latent frame, and its width axis.</summary>
    private static (double[] Rows, double[] Width) FrameGrid(int latentHeight, int latentWidth)
    {
        double area = Math.Sqrt((double)latentHeight * latentWidth);
        double[] height = Axis(latentHeight, area);
        double[] width = Axis(latentWidth, area);
        var rows = new double[height.Length * width.Length * 2];
        for (int y = 0; y < height.Length; y++)
        {
            for (int x = 0; x < width.Length; x++)
            {
                rows[(y * width.Length + x) * 2] = height[y];
                rows[(y * width.Length + x) * 2 + 1] = width[x];
            }
        }

        return (rows, width);
    }

    /// <summary>One spatial axis: dimension / patch positions from (1 − ratio) / 2 in steps of ratio / count, times 32 (the end excluded).</summary>
    private static double[] Axis(int dimension, double area)
    {
        int count = dimension / Patch;
        double ratio = dimension / area;
        double left = (1.0 - ratio) / 2.0;
        double step = ratio / count;
        var axis = new double[count];
        for (int i = 0; i < count; i++)
        {
            axis[i] = (left + i * step) * SpatialScale;
        }

        return axis;
    }

    private static void Add(List<double> positions, double t, double h, double w)
    {
        positions.Add(t);
        positions.Add(h);
        positions.Add(w);
    }

    private static void AddFrame(List<double> positions, double time, (double[] Rows, double[] Width) grid)
    {
        for (int i = 0; i < grid.Rows.Length; i += 2)
        {
            Add(positions, time, grid.Rows[i], grid.Rows[i + 1]);
        }
    }

    private static void AddVideo(List<double> positions, double origin, int frames, (double[] Rows, double[] Width) grid)
    {
        double time = origin;
        for (int frame = 0; frame < frames; frame++)
        {
            AddFrame(positions, time, grid);
            time += FrameRescale * s_framesPerLatent[frame % s_framesPerLatent.Length];
        }
    }

    /// <summary>Channel-major stereo rows: the first channel at the low end of the width axis, the second at the high end.</summary>
    private static void AddAudio(List<double> positions, double origin, int audioFrames, double[] width)
    {
        for (int channel = 0; channel < AudioChannels; channel++)
        {
            for (int i = 0; i < audioFrames; i++)
            {
                Add(positions, origin + i, 0, channel == 0 ? width[0] : width[^1]);
            }
        }
    }
}
