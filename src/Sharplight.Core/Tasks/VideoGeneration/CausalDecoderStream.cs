using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.VideoGeneration;

/// <summary>
/// Streams a causal video VAE over chunks: the decoder over latent frames (<see cref="VideoDiffusionGraphs.VaeDecodeFirst"/>, then
/// <see cref="VideoDiffusionGraphs.VaeDecodeNext"/> per further latent frame) or the encoder over frames
/// (<see cref="VideoDiffusionGraphs.VaeEncode"/>, then <see cref="VideoDiffusionGraphs.VaeEncodeNext"/>), keeping per cache name the last
/// two input frames of each causal convolution (zeros before the first) between the runs; a cache input of one frame gets the last one.
/// One instance per video and direction.
/// </summary>
internal sealed class CausalDecoderStream
{
    private readonly Dictionary<string, float[]> _caches = new(StringComparer.Ordinal);

    /// <summary>Decodes one latent frame into planar frames [n, 3, H, W] in [0, 1].</summary>
    /// <param name="decoder">The first-frame decoder for the first call, the next-frame decoder after it.</param>
    /// <param name="latentFrame">The latent frame [C, 1, h, w] in model space.</param>
    /// <returns>The decoded frames' values and their count.</returns>
    public (float[] Pixels, int Frames) Decode(CompiledModel decoder, float[] latentFrame)
    {
        var parameters = RunChunk(decoder, VideoDiffusionGraphs.Latent, latentFrame);
        var frameShape = decoder.OutputShape(VideoDiffusionGraphs.Frames, parameters);
        var pixels = new float[frameShape.Aggregate(1L, (a, b) => a * b)];
        decoder.GetOutput<float>(VideoDiffusionGraphs.Frames, pixels);
        return (pixels, (int)frameShape[0]);
    }

    /// <summary>Encodes one chunk of frames (the first image, or temporal-compression frames) into the next latent frame.</summary>
    /// <param name="encoder">The first-chunk encoder for the first call, the next-chunk encoder after it.</param>
    /// <param name="inputName">The input: <see cref="VideoDiffusionGraphs.Image"/> [3, H, W] or <see cref="VideoDiffusionGraphs.Frames"/> [3, r, H, W].</param>
    /// <param name="pixels">The chunk's pixels in [0, 1].</param>
    /// <returns>The normalized latent frame [C, h, w].</returns>
    public float[] Encode(CompiledModel encoder, string inputName, float[] pixels)
    {
        var parameters = RunChunk(encoder, inputName, pixels);
        var latent = new float[encoder.OutputShape(VideoDiffusionGraphs.Latent, parameters).Aggregate(1L, (a, b) => a * b)];
        encoder.GetOutput<float>(VideoDiffusionGraphs.Latent, latent);
        return latent;
    }

    /// <summary>Runs one chunk with the carried caches and keeps the new ones.</summary>
    private RunParameters RunChunk(CompiledModel graph, string inputName, float[] values)
    {
        graph.SetInput<float>(graph.Graph.Inputs.Single(i => i.Name == inputName), values);
        foreach (var input in graph.Graph.Inputs.Where(i => i.Name.StartsWith(VideoDiffusionGraphs.CacheInPrefix, StringComparison.Ordinal)))
        {
            string name = input.Name[VideoDiffusionGraphs.CacheInPrefix.Length..];
            long wanted = input.Shape.Elements();
            // The input is copied when it is set: the stored cache's last frames go in as they are (no copy per chunk, #1413).
            ReadOnlySpan<float> cache = _caches.TryGetValue(name, out var stored) ? stored.AsSpan(stored.Length - (int)wanted) : new float[wanted];
            graph.SetInput(input, cache);
        }

        var parameters = new RunParameters();
        graph.Run(parameters);
        foreach (string output in graph.Graph.Outputs.Keys)
        {
            if (!output.StartsWith(VideoDiffusionGraphs.CacheOutPrefix, StringComparison.Ordinal))
            {
                continue;
            }

            string name = output[VideoDiffusionGraphs.CacheOutPrefix.Length..];
            var shape = graph.OutputShape(output, parameters);
            _caches[name] = KeepLastTwo(graph, output, _caches.GetValueOrDefault(name), (int)shape[0], (int)(shape.Aggregate(1L, (a, b) => a * b) / shape[0]));
        }

        return parameters;
    }

    /// <summary>Decodes one latent frame into 8-bit RGB frames.</summary>
    /// <param name="decoder">The first-frame decoder for the first call, the next-frame decoder after it.</param>
    /// <param name="latentFrame">The latent frame [C, 1, h, w] in model space.</param>
    /// <param name="width">Frame width.</param>
    /// <param name="height">Frame height.</param>
    /// <param name="pool">The pool the frames' pixels are rented from.</param>
    public List<RgbImage> DecodeImages(CompiledModel decoder, float[] latentFrame, int width, int height, BufferPool? pool = null)
    {
        var (pixels, count) = Decode(decoder, latentFrame);
        int frameValues = 3 * width * height;
        var frames = new List<RgbImage>(count);
        for (int f = 0; f < count; f++)
        {
            frames.Add(RgbImage.FromPlanar(pixels.AsSpan(f * frameValues, frameValues), width, height, 0f, 1f, pool));
        }

        return frames;
    }

    /// <summary>
    /// The last two frames of the previous cache (zeros when absent) followed by the fresh frames of <paramref name="output"/>, kept in
    /// the previous cache's array when it has the size: only the fresh output's last two frames are read, straight into it. A
    /// full-frame decode of 720×480 CogVideoX carries about 5.4 GB of caches; reading each chunk's caches into new arrays and copying
    /// them again left about three times that in garbage per chunk and took the test process past 24 GB (#1413).
    /// </summary>
    private static float[] KeepLastTwo(CompiledModel graph, string output, float[]? previous, int freshFrames, int frameValues)
    {
        var cache = previous is not null && previous.Length == 2 * frameValues ? previous : new float[2 * frameValues];
        if (freshFrames >= 2)
        {
            graph.GetOutput(output, (long)(freshFrames - 2) * frameValues * sizeof(float), MemoryMarshal.AsBytes(cache.AsSpan()));
            return cache;
        }

        // A new array is zeros; the previous cache's last frame moves to the front (CopyTo handles the overlap when it is the same array).
        previous?.AsSpan(previous.Length - frameValues).CopyTo(cache);

        graph.GetOutput(output, 0, MemoryMarshal.AsBytes(cache.AsSpan(frameValues)));
        return cache;
    }
}
