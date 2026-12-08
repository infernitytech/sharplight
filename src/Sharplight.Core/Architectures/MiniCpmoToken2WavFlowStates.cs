using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The device-resident caches of token2wav's streamed chunks (#1575, #1583; <see cref="MiniCpmoToken2WavFlowGraph"/>, the encoder of
/// <see cref="MiniCpmoToken2WavGraphs.BuildEncoder"/> over states):
/// <list type="bullet">
/// <item>the flow's: per Euler step and estimator block a key state and a value state of two regions of <see cref="RegionRows"/> rows each (the
/// conditional evaluation's, then the unconditional one's), then the resident copy of a voice's prompt cache (<see cref="PristineFrames"/> rows per
/// evaluation, conditional then unconditional, from row 2R on) [2R + 2 · pristine, heads, head dim], and the convolution rows [4, 2 · hidden]
/// (conditional two rows, then unconditional), followed by the resident copy's four rows when there is one;</item>
/// <item>the conformer's: per layer its keys | values [rows, heads, 2 · head dim], <see cref="TokenRows"/> rows (twice as many for the frame-rate
/// layers) of cache in order (the prompt first, a chunk's rows appended after the cached ones), then the resident copy of the voice's
/// <see cref="PristineTokens"/> prompt rows (twice as many for the frame-rate layers).</item>
/// </list>
/// The flow graph, the encoder and the graph that loads a voice's prompt cache into them (<see cref="MiniCpmoToken2WavFlowGraph.BuildInit"/>) reference
/// the same objects, so the latter two, compiled in the flow graph's state scope, use the flow graph's buffers. With a resident copy a stream of the voice
/// that is already resident starts with a device copy of those rows (<c>CompiledModel.CopyStateRows</c>) instead of reading and uploading them.
/// </summary>
internal sealed class MiniCpmoToken2WavFlowStates
{
    /// <summary>Creates the states.</summary>
    /// <param name="steps">Euler steps.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="regionRows">Rows of one evaluation's region (the chunk's rows, the trimmed cache and room for the cache to move down).</param>
    /// <param name="pristineFrames">Rows per evaluation of the resident prompt cache (0: none).</param>
    /// <param name="layers">Conformer layers at the token rate.</param>
    /// <param name="upLayers">Conformer layers at the frame rate.</param>
    /// <param name="tokenRows">Cache rows of a token-rate conformer layer (the trimmed cache and a chunk's rows).</param>
    /// <param name="pristineTokens">Rows of a token-rate layer's resident prompt cache (0 when <paramref name="pristineFrames"/> is 0).</param>
    public MiniCpmoToken2WavFlowStates(int steps, int blocks, int regionRows, int pristineFrames, int layers, int upLayers, int tokenRows, int pristineTokens)
    {
        Steps = steps;
        Blocks = blocks;
        RegionRows = regionRows;
        PristineFrames = pristineFrames;
        TokenLayers = layers;
        TokenRows = tokenRows;
        PristineTokens = pristineTokens;
        Keys = new StateDefinition[steps * blocks];
        Values = new StateDefinition[steps * blocks];
        Conv = new StateDefinition[steps * blocks];
        var kvShape = new Shape((2L * regionRows) + (2L * pristineFrames), MiniCpmoToken2WavGraphs.Heads, MiniCpmoToken2WavGraphs.HeadDim);
        var convShape = new Shape(ConvRows, 2 * MiniCpmoToken2WavGraphs.Hidden);
        for (int s = 0; s < steps; s++)
        {
            for (int i = 0; i < blocks; i++)
            {
                string g = $"flow.decoder.estimator.blocks.{i}";
                Keys[Index(s, i)] = new StateDefinition { Name = $"t2w_flow.{s}.{i}.k", Type = DataType.F32, Shape = kvShape, Group = g };
                Values[Index(s, i)] = new StateDefinition { Name = $"t2w_flow.{s}.{i}.v", Type = DataType.F32, Shape = kvShape, Group = g };
                Conv[Index(s, i)] = new StateDefinition { Name = $"t2w_flow.{s}.{i}.conv", Type = DataType.F32, Shape = convShape, Group = g };
            }
        }

        Layers = new StateDefinition[layers + upLayers];
        for (int l = 0; l < Layers.Length; l++)
        {
            int scale = LayerScale(l);
            string g = l < layers ? $"flow.encoder.encoders.{l}" : $"flow.encoder.up_encoders.{l - layers}";
            Layers[l] = new StateDefinition
            {
                Name = $"t2w_conformer.{l}.kv",
                Type = DataType.F32,
                Shape = new Shape((long)scale * (tokenRows + pristineTokens), MiniCpmoToken2WavGraphs.Heads, 2 * MiniCpmoToken2WavGraphs.HeadDim),
                Group = g,
            };
        }
    }

    /// <summary>Euler steps.</summary>
    public int Steps { get; }

    /// <summary>Estimator blocks.</summary>
    public int Blocks { get; }

    /// <summary>Rows of one evaluation's region; the unconditional region starts at this row.</summary>
    public int RegionRows { get; }

    /// <summary>Rows per evaluation of the resident prompt cache (from row 2R on: conditional, then unconditional); 0 without one.</summary>
    public int PristineFrames { get; }

    /// <summary>Whether the states hold a resident copy of a voice's prompt cache.</summary>
    public bool HasPristine => PristineFrames > 0;

    /// <summary>Rows of the convolution states: the live four, then the resident copy's four.</summary>
    public int ConvRows => HasPristine ? 8 : 4;

    /// <summary>Conformer layers at the token rate (the frame-rate ones follow in <see cref="Layers"/>).</summary>
    public int TokenLayers { get; }

    /// <summary>Cache rows of a token-rate conformer layer (twice as many for a frame-rate one); the resident copy follows.</summary>
    public int TokenRows { get; }

    /// <summary>Rows of a token-rate layer's resident prompt cache (twice as many for a frame-rate one).</summary>
    public int PristineTokens { get; }

    /// <summary>The key states by <see cref="Index"/>.</summary>
    public StateDefinition[] Keys { get; }

    /// <summary>The value states by <see cref="Index"/>.</summary>
    public StateDefinition[] Values { get; }

    /// <summary>The convolution-row states by <see cref="Index"/>.</summary>
    public StateDefinition[] Conv { get; }

    /// <summary>The conformer layers' keys | values states (token-rate layers first).</summary>
    public StateDefinition[] Layers { get; }

    /// <summary>The device memory the states take.</summary>
    public long Bytes
    {
        get
        {
            const long row = MiniCpmoToken2WavGraphs.Heads * MiniCpmoToken2WavGraphs.HeadDim;
            long flow = Steps * Blocks * ((2 * row * ((2L * RegionRows) + (2L * PristineFrames))) + (ConvRows * 2L * MiniCpmoToken2WavGraphs.Hidden));
            long conformer = Layers.Select((_, l) => (long)LayerScale(l) * (TokenRows + PristineTokens) * 2 * row).Sum();
            return (flow + conformer) * sizeof(float);
        }
    }

    /// <summary>The device memory of the resident prompt-cache copy.</summary>
    public long PristineBytes
    {
        get
        {
            const long row = MiniCpmoToken2WavGraphs.Heads * MiniCpmoToken2WavGraphs.HeadDim;
            long flow = HasPristine ? Steps * Blocks * ((2 * row * 2L * PristineFrames) + (4L * 2 * MiniCpmoToken2WavGraphs.Hidden)) : 0;
            long conformer = Layers.Select((_, l) => (long)LayerScale(l) * PristineTokens * 2 * row).Sum();
            return (flow + conformer) * sizeof(float);
        }
    }

    /// <summary>The index of a step's block.</summary>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    public int Index(int step, int block) => (step * Blocks) + block;

    /// <summary>1 for a token-rate conformer layer, 2 for a frame-rate one (its rows per token).</summary>
    /// <param name="layer">The layer.</param>
    public int LayerScale(int layer) => layer < TokenLayers ? 1 : 2;
}
