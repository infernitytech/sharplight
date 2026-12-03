using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// A token2wav voice's prompt cache: either a model's built-in voice (<see cref="MiniCpmoToken2WavAdapter"/>'s <c>voices/{name}/*</c> attachments; the
/// small parts read once, the estimator's keys and values read per evaluation from the attachment) or one taken from a recording
/// (<see cref="MiniCpmoToken2WavCloning"/>; every part in memory). Never changed; a <see cref="MiniCpmoToken2WavStream"/> starts from it.
/// </summary>
internal sealed class MiniCpmoToken2WavVoice
{
    private const int HeadWidth = MiniCpmoToken2WavGraphs.Heads * 2 * MiniCpmoToken2WavGraphs.HeadDim;
    private readonly IWeightSource? _estimatorKv;
    private readonly float[][]? _blockKv;
    private readonly float[] _estimatorConv;
    private readonly float[][] _layerCaches;
    private readonly int _blocks;
    private readonly int _steps;

    /// <summary>Reads a voice's parts.</summary>
    /// <param name="model">The token2wav model.</param>
    /// <param name="prefix">The voice's attachment prefix (<c>voices/{name}/</c>).</param>
    /// <param name="layers">Conformer layers at the token rate.</param>
    /// <param name="upLayers">Conformer layers at the frame rate.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="steps">Euler steps.</param>
    public MiniCpmoToken2WavVoice(TaskModel model, string prefix, int layers, int upLayers, int blocks, int steps)
    {
        const int heads = MiniCpmoToken2WavGraphs.Heads;
        const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
        _blocks = blocks;
        _steps = steps;
        var component = model.Description.Component(MiniCpmoToken2WavAdapter.VocoderRole);
        IWeightSource Source(string part) => model.Definition.Attachments[component.Attachments[prefix + part]];
        Speaker = Floats(Source(MiniCpmoToken2WavAdapter.SpeakerPart));
        var conformerConv = Floats(Source(MiniCpmoToken2WavAdapter.ConformerConvPart));
        LookaheadCache = conformerConv[..(2 * MiniCpmoToken2WavGraphs.Hidden)];
        UpsampleCache = conformerConv[(2 * MiniCpmoToken2WavGraphs.Hidden)..];
        _estimatorConv = Floats(Source(MiniCpmoToken2WavAdapter.EstimatorConvPart));
        var kv = Floats(Source(MiniCpmoToken2WavAdapter.ConformerKvPart));
        int doubled = kv.Length / ((layers + upLayers) * heads * width);
        PromptTokens = doubled / 2;
        _layerCaches = new float[layers + upLayers][];
        for (int l = 0; l < _layerCaches.Length; l++)
        {
            // Token-rate layers hold their P rows twice ([cache, cache]); the frame-rate layers hold 2P rows.
            int rows = l < layers ? PromptTokens : doubled;
            var cache = new float[heads * rows * width];
            for (int h = 0; h < heads; h++)
            {
                for (int r = 0; r < rows; r++)
                {
                    kv.AsSpan((((((l * heads) + h) * doubled) + r) * width), width).CopyTo(cache.AsSpan(((r * heads) + h) * width));
                }
            }

            _layerCaches[l] = cache;
        }

        _estimatorKv = Source(MiniCpmoToken2WavAdapter.EstimatorKvPart);
        PromptFrames = (int)(_estimatorKv.ByteLength / sizeof(float) / (2L * steps * blocks * heads * width));
        if (PromptFrames != 2 * PromptTokens || _estimatorConv.Length != 2 * steps * blocks * 2 * 2 * MiniCpmoToken2WavGraphs.Hidden
            || conformerConv.Length != 6 * MiniCpmoToken2WavGraphs.Hidden)
        {
            throw new InvalidDataException($"The token2wav voice '{prefix}' does not fit the model: {PromptTokens} prompt tokens, {PromptFrames} cached frames for {steps} steps of {blocks} blocks.");
        }
    }

    /// <summary>A voice from its parts in memory (the prompt pass's outputs, time-major).</summary>
    /// <param name="speaker">The x-vector [192].</param>
    /// <param name="lookaheadCache">The last two pre-lookahead rows [2, 512].</param>
    /// <param name="upsampleCache">The last four upsampled rows [4, 512].</param>
    /// <param name="layerCaches">Every conformer layer's keys | values [rows, heads, 128] (token-rate layers first: P rows, then 2P).</param>
    /// <param name="blockKv">Every estimator block's keys | values [2P, heads, 128], indexed ((batch · steps) + step) · blocks + block.</param>
    /// <param name="estimatorConv">Every estimator block's convolution rows [2, 1024] in the same order.</param>
    /// <param name="promptTokens">The prompt's speech tokens P.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="steps">Euler steps.</param>
    public MiniCpmoToken2WavVoice(float[] speaker, float[] lookaheadCache, float[] upsampleCache, float[][] layerCaches, float[][] blockKv, float[] estimatorConv,
        int promptTokens, int blocks, int steps)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(blockKv.Length, 2 * steps * blocks, nameof(blockKv));
        ArgumentOutOfRangeException.ThrowIfNotEqual(estimatorConv.Length, 2 * steps * blocks * 4 * MiniCpmoToken2WavGraphs.Hidden, nameof(estimatorConv));
        Speaker = speaker;
        LookaheadCache = lookaheadCache;
        UpsampleCache = upsampleCache;
        _layerCaches = layerCaches;
        _blockKv = blockKv;
        _estimatorConv = estimatorConv;
        _blocks = blocks;
        _steps = steps;
        PromptTokens = promptTokens;
        PromptFrames = 2 * promptTokens;
    }

    /// <summary>The x-vector [192].</summary>
    public float[] Speaker { get; }

    /// <summary>The prompt's last two pre-lookahead rows [2, 512].</summary>
    public float[] LookaheadCache { get; }

    /// <summary>The prompt's last four upsampled rows [4, 512].</summary>
    public float[] UpsampleCache { get; }

    /// <summary>The prompt's speech tokens (rows of the token-rate conformer caches).</summary>
    public int PromptTokens { get; }

    /// <summary>The prompt's mel frames (rows of the frame-rate conformer caches and of the estimator caches).</summary>
    public int PromptFrames { get; }

    /// <summary>The keys | values [rows, heads, 128] of a conformer layer (token-rate layers first); not to be changed.</summary>
    /// <param name="layer">The layer.</param>
    public float[] LayerCache(int layer) => _layerCaches[layer];

    /// <summary>
    /// Reads the keys | values (stored [heads, C, 128]) and the convolution rows of a block at a step for the conditional (0) or unconditional (1)
    /// evaluation into new arrays: [C, heads, 128] and [2, 1024].
    /// </summary>
    /// <param name="batch">0 for the conditional evaluation, 1 for the unconditional one.</param>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    public (float[] Kv, float[] Conv) ReadBlockCache(int batch, int step, int block)
    {
        int length = PromptFrames * HeadWidth;
        const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
        long index = (((long)batch * _steps) + step) * _blocks + block;
        int convLength = 4 * MiniCpmoToken2WavGraphs.Hidden;
        if (_blockKv is not null)
        {
            return ((float[])_blockKv[index].Clone(), _estimatorConv.AsSpan((int)(index * convLength), convLength).ToArray());
        }

        var stored = new float[length];
        _estimatorKv!.Read(index * length * sizeof(float), MemoryMarshal.AsBytes(stored.AsSpan()));
        var kv = new float[length];
        for (int h = 0; h < MiniCpmoToken2WavGraphs.Heads; h++)
        {
            for (int r = 0; r < PromptFrames; r++)
            {
                stored.AsSpan(((h * PromptFrames) + r) * width, width).CopyTo(kv.AsSpan(((r * MiniCpmoToken2WavGraphs.Heads) + h) * width));
            }
        }

        return (kv, _estimatorConv.AsSpan((int)(index * convLength), convLength).ToArray());
    }

    private static float[] Floats(IWeightSource source)
    {
        var values = new float[source.ByteLength / sizeof(float)];
        source.Read(0, MemoryMarshal.AsBytes(values.AsSpan()));
        return values;
    }
}
