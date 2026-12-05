using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The device-resident caches of token2wav's flow (#1575, <see cref="MiniCpmoToken2WavFlowGraph"/>): per Euler step and estimator block a key state and
/// a value state of two regions of <see cref="RegionRows"/> rows each (the conditional evaluation's, then the unconditional one's) [2R, heads, head dim],
/// and the convolution rows [4, 2 · hidden] (conditional two rows, then unconditional). The flow graph and the graph that loads a voice's prompt cache
/// into them (<see cref="MiniCpmoToken2WavFlowGraph.BuildInit"/>) reference the same objects, so the second, compiled in the first's state scope, writes
/// the first's buffers.
/// </summary>
internal sealed class MiniCpmoToken2WavFlowStates
{
    /// <summary>Creates the states.</summary>
    /// <param name="steps">Euler steps.</param>
    /// <param name="blocks">Estimator blocks.</param>
    /// <param name="regionRows">Rows of one evaluation's region (the chunk's rows, the trimmed cache and room for the cache to move down).</param>
    public MiniCpmoToken2WavFlowStates(int steps, int blocks, int regionRows)
    {
        Steps = steps;
        Blocks = blocks;
        RegionRows = regionRows;
        Keys = new StateDefinition[steps * blocks];
        Values = new StateDefinition[steps * blocks];
        Conv = new StateDefinition[steps * blocks];
        var kvShape = new Shape(2L * regionRows, MiniCpmoToken2WavGraphs.Heads, MiniCpmoToken2WavGraphs.HeadDim);
        var convShape = new Shape(4, 2 * MiniCpmoToken2WavGraphs.Hidden);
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
    }

    /// <summary>Euler steps.</summary>
    public int Steps { get; }

    /// <summary>Estimator blocks.</summary>
    public int Blocks { get; }

    /// <summary>Rows of one evaluation's region; the unconditional region starts at this row.</summary>
    public int RegionRows { get; }

    /// <summary>The key states by <see cref="Index"/>.</summary>
    public StateDefinition[] Keys { get; }

    /// <summary>The value states by <see cref="Index"/>.</summary>
    public StateDefinition[] Values { get; }

    /// <summary>The convolution-row states by <see cref="Index"/>.</summary>
    public StateDefinition[] Conv { get; }

    /// <summary>The device memory the states take.</summary>
    public long Bytes => Steps * Blocks * ((2L * 2 * RegionRows * MiniCpmoToken2WavGraphs.Heads * MiniCpmoToken2WavGraphs.HeadDim) + (8L * MiniCpmoToken2WavGraphs.Hidden)) * sizeof(float);

    /// <summary>The index of a step's block.</summary>
    /// <param name="step">The Euler step.</param>
    /// <param name="block">The block.</param>
    public int Index(int step, int block) => (step * Blocks) + block;
}
