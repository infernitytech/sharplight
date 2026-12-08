using System.Buffers;
using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// A token2wav voice's prompt cache: either a model's built-in voice (<see cref="MiniCpmoToken2WavAdapter"/>'s <c>voices/{name}/*</c> attachments; the
/// small parts read once, the estimator's keys and values read per evaluation from the attachment) or one taken from a recording
/// (<see cref="MiniCpmoToken2WavCloning"/>; every part in memory). Never changed; a <see cref="MiniCpmoToken2WavStream"/> starts from it.
/// </summary>
internal sealed class MiniCpmoToken2WavVoice
{
    /// <summary>
    /// The voice-profile tensors of a token2wav voice (<see cref="ToProfileTensors"/>), named and laid out as in openbmb's <c>prompt_cache.gguf</c>, and the
    /// voice part each one is (<see cref="MiniCpmoToken2WavAdapter.SpeakerPart"/>, ...).
    /// </summary>
    public static readonly IReadOnlyList<(string Tensor, string Part)> ProfileTensors =
    [
        ("spk_cb", MiniCpmoToken2WavAdapter.SpeakerPart),
        ("conformer_cnn_cache", MiniCpmoToken2WavAdapter.ConformerConvPart),
        ("conformer_att_cache", MiniCpmoToken2WavAdapter.ConformerKvPart),
        ("estimator_cnn_cache", MiniCpmoToken2WavAdapter.EstimatorConvPart),
        ("estimator_att_cache", MiniCpmoToken2WavAdapter.EstimatorKvPart),
    ];

    private const int SpeakerWidth = 192;
    private const int HeadWidth = MiniCpmoToken2WavGraphs.Heads * 2 * MiniCpmoToken2WavGraphs.HeadDim;
    private readonly IWeightSource? _estimatorKv;
    private readonly float[][]? _blockKv;
    private readonly float[] _estimatorConv;
    private readonly float[][] _layerCaches;
    private readonly int _blocks;
    private readonly int _steps;

    /// <summary>Reads a model's built-in voice from its attachments.</summary>
    /// <param name="model">The token2wav model.</param>
    /// <param name="prefix">The voice's attachment prefix (<c>voices/{name}/</c>).</param>
    /// <param name="layers">Conformer layers at the token rate.</param>
    /// <param name="upLayers">Conformer layers at the frame rate.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="steps">Euler steps.</param>
    public MiniCpmoToken2WavVoice(TaskModel model, string prefix, int layers, int upLayers, int blocks, int steps)
        : this(AttachmentsOf(model, prefix), prefix, layers, upLayers, blocks, steps)
    {
    }

    /// <summary>
    /// Reads a voice's parts in <c>prompt_cache.gguf</c>'s layout (<see cref="ProfileTensors"/>): the small parts once, the estimator's keys and values per
    /// evaluation from <paramref name="part"/>'s source (a mapped attachment or a file range: never held in memory as a whole).
    /// </summary>
    /// <param name="part">The source of a voice part (<see cref="MiniCpmoToken2WavAdapter.SpeakerPart"/>, ...).</param>
    /// <param name="label">Names the voice in errors.</param>
    /// <param name="layers">Conformer layers at the token rate.</param>
    /// <param name="upLayers">Conformer layers at the frame rate.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="steps">Euler steps.</param>
    /// <exception cref="InvalidDataException">The parts do not fit the model.</exception>
    public MiniCpmoToken2WavVoice(Func<string, IWeightSource> part, string label, int layers, int upLayers, int blocks, int steps)
    {
        const int heads = MiniCpmoToken2WavGraphs.Heads;
        const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
        _blocks = blocks;
        _steps = steps;
        ArgumentNullException.ThrowIfNull(part);
        IWeightSource Source(string name) => part(name);
        Speaker = WeightValues.ReadF32(Source(MiniCpmoToken2WavAdapter.SpeakerPart));
        var conformerConv = WeightValues.ReadF32(Source(MiniCpmoToken2WavAdapter.ConformerConvPart));
        LookaheadCache = conformerConv[..(2 * MiniCpmoToken2WavGraphs.Hidden)];
        UpsampleCache = conformerConv[(2 * MiniCpmoToken2WavGraphs.Hidden)..];
        _estimatorConv = WeightValues.ReadF32(Source(MiniCpmoToken2WavAdapter.EstimatorConvPart));
        var kv = WeightValues.ReadF32(Source(MiniCpmoToken2WavAdapter.ConformerKvPart));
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
            || conformerConv.Length != 6 * MiniCpmoToken2WavGraphs.Hidden || Speaker.Length != SpeakerWidth
            || kv.Length != (layers + upLayers) * heads * doubled * width || doubled % 2 != 0)
        {
            throw new InvalidDataException($"The token2wav voice '{label}' does not fit the model: {PromptTokens} prompt tokens, {PromptFrames} cached frames for {steps} steps of {blocks} blocks.");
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
    /// evaluation: the keys | values into <paramref name="kv"/> [C, heads, 128], the convolution rows [2, 1024] into a new array (returned).
    /// </summary>
    /// <param name="batch">0 for the conditional evaluation, 1 for the unconditional one.</param>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    /// <param name="kv">Receives the keys | values (<see cref="PromptFrames"/> rows).</param>
    public float[] ReadBlockCache(int batch, int step, int block, Span<float> kv)
    {
        int length = PromptFrames * HeadWidth;
        ArgumentOutOfRangeException.ThrowIfNotEqual(kv.Length, length, nameof(kv));
        const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
        long index = (((long)batch * _steps) + step) * _blocks + block;
        int convLength = 4 * MiniCpmoToken2WavGraphs.Hidden;
        var conv = _estimatorConv.AsSpan((int)(index * convLength), convLength).ToArray();
        if (_blockKv is not null)
        {
            _blockKv[index].CopyTo(kv);
            return conv;
        }

        var stored = ArrayPool<float>.Shared.Rent(length);
        try
        {
            _estimatorKv!.Read(index * length * sizeof(float), MemoryMarshal.AsBytes(stored.AsSpan(0, length)));
            for (int h = 0; h < MiniCpmoToken2WavGraphs.Heads; h++)
            {
                for (int r = 0; r < PromptFrames; r++)
                {
                    stored.AsSpan(((h * PromptFrames) + r) * width, width).CopyTo(kv[(((r * MiniCpmoToken2WavGraphs.Heads) + h) * width)..]);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(stored);
        }

        return conv;
    }

    /// <summary>
    /// The voice as voice-profile tensors in <c>prompt_cache.gguf</c>'s layout (<see cref="ProfileTensors"/>; outermost dimension first): <c>spk_cb</c> [192],
    /// <c>conformer_cnn_cache</c> [6, 512], <c>conformer_att_cache</c> [layers, 8, 2P, 128] (the token-rate layers hold their P rows twice),
    /// <c>estimator_cnn_cache</c> [2, steps · blocks, 2, 1024] and <c>estimator_att_cache</c> [2, steps · blocks · 8, 2P, 128] (cond, then uncond).
    /// </summary>
    public Dictionary<string, VoiceTensor> ToProfileTensors()
    {
        const int heads = MiniCpmoToken2WavGraphs.Heads;
        const int width = 2 * MiniCpmoToken2WavGraphs.HeadDim;
        int frames = PromptFrames;
        int layers = _layerCaches.Length;
        var conformerKv = new float[(long)layers * heads * frames * width];
        for (int l = 0; l < layers; l++)
        {
            var cache = _layerCaches[l];
            int rows = cache.Length / (heads * width);
            for (int h = 0; h < heads; h++)
            {
                for (int r = 0; r < frames; r++)
                {
                    cache.AsSpan((((r % rows) * heads) + h) * width, width).CopyTo(conformerKv.AsSpan((((((l * heads) + h) * frames) + r) * width)));
                }
            }
        }

        int evaluations = 2 * _steps * _blocks;
        long blockLength = (long)frames * HeadWidth;
        var estimatorKv = new byte[checked(evaluations * blockLength * sizeof(float))];
        var target = MemoryMarshal.Cast<byte, float>(estimatorKv.AsSpan());
        for (int index = 0; index < evaluations; index++)
        {
            var stored = target.Slice((int)(index * blockLength), (int)blockLength);
            if (_blockKv is null)
            {
                _estimatorKv!.Read(index * blockLength * sizeof(float), MemoryMarshal.AsBytes(stored));
                continue;
            }

            var kv = _blockKv[index];
            for (int h = 0; h < heads; h++)
            {
                for (int r = 0; r < frames; r++)
                {
                    kv.AsSpan(((r * heads) + h) * width, width).CopyTo(stored.Slice(((h * frames) + r) * width, width));
                }
            }
        }

        return new Dictionary<string, VoiceTensor>(StringComparer.Ordinal)
        {
            ["spk_cb"] = VoiceTensor.From(Speaker),
            ["conformer_cnn_cache"] = VoiceTensor.From([.. LookaheadCache, .. UpsampleCache], [6, MiniCpmoToken2WavGraphs.Hidden]),
            ["conformer_att_cache"] = VoiceTensor.From(conformerKv, [layers, heads, frames, width]),
            ["estimator_cnn_cache"] = VoiceTensor.From(_estimatorConv, [2, _steps * _blocks, 2, 2 * MiniCpmoToken2WavGraphs.Hidden]),
            ["estimator_att_cache"] = new VoiceTensor(VoiceTensor.Float32, [2, _steps * _blocks * heads, frames, width], estimatorKv),
        };
    }

    /// <summary>The voice part sources of voice-profile tensors in <c>prompt_cache.gguf</c>'s layout (<see cref="ProfileTensors"/>; not copied).</summary>
    /// <param name="tensors">The tensors by name.</param>
    /// <param name="label">Names the voice in errors.</param>
    /// <exception cref="InvalidDataException">A tensor is missing.</exception>
    public static Func<string, IWeightSource> PartsOf(IReadOnlyDictionary<string, IWeightSource> tensors, string label)
    {
        var parts = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
        foreach (var (tensor, part) in ProfileTensors)
        {
            parts[part] = tensors.TryGetValue(tensor, out var source) ? source : throw new InvalidDataException($"The token2wav voice '{label}' has no '{tensor}' data.");
        }

        return part => parts[part];
    }

    private static Func<string, IWeightSource> AttachmentsOf(TaskModel model, string prefix)
    {
        var component = model.Description.Component(MiniCpmoToken2WavAdapter.VocoderRole);
        return part => model.Definition.Attachments[component.Attachments[prefix + part]];
    }
}
