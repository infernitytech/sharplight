using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Tasks;

/// <summary>
/// Adds up the estimates (<see cref="TaskModel.EstimateComponent"/>) of the graphs a task client holds at its peak, for
/// <see cref="ITaskClientFactory.EstimateFootprint"/> (#2449). Graphs the client keeps count their activations and state each (every compilation
/// has its own arena); graphs released before the next ones compile count as the largest of those stages. Weights count once by name: the graphs
/// of a model upload a weight once per device (<see cref="TaskModel.SharedWeights"/>), whether a graph is compiled at several sizes or two graphs read
/// one backbone. A graph's new weights count its estimate's share of them (devices that repack weights hold other bytes than the stored ones).
/// </summary>
/// <param name="model">The model the graphs belong to, loaded with or without devices.</param>
internal sealed class GraphFootprint(TaskModel model)
{
    private readonly HashSet<string> _seen = new(StringComparer.Ordinal);
    private long _weights;
    private long _states;
    private long _activations;

    /// <summary>The weights once, the held graphs' state and activations, plus the largest of the released stages.</summary>
    public ModelFootprint Total => new(_weights, _states, _activations);

    /// <summary>Adds a graph the client keeps compiled (at load, or from a request on).</summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">The component's graph.</param>
    /// <param name="dimensions">The fixed sizes the client compiles it with, or null for the built ones.</param>
    public GraphFootprint Hold(string role, string graph, IReadOnlyDictionary<string, long>? dimensions = null)
    {
        var part = Part(role, graph, dimensions);
        _states += part.StateBytes;
        _activations += part.ActivationBytes;
        return this;
    }

    /// <summary>
    /// Adds a graph the client keeps compiled through <see cref="TaskModel.Compile"/> rather than <see cref="TaskModel.CompileComponent"/> (#2469):
    /// sized with the bounds the client passes there.
    /// </summary>
    /// <param name="graph">The graph as the client compiles it.</param>
    /// <param name="symbolBounds">The symbol bounds the client passes, or null.</param>
    /// <param name="maxTokens">The row bound the client passes, or null for <see cref="TaskLoadOptions.MaxBatchTokens"/>.</param>
    /// <param name="contextLength">The context bound the client passes, or null for <see cref="TaskLoadOptions.ContextLength"/>.</param>
    public GraphFootprint HoldGraph(ComputeGraph graph, IReadOnlyDictionary<string, long>? symbolBounds = null, long? maxTokens = null, long? contextLength = null)
    {
        var part = Weigh(graph, model.EstimateGraph(graph, symbolBounds, maxTokens, contextLength));
        _states += part.StateBytes;
        _activations += part.ActivationBytes;
        return this;
    }

    /// <summary>
    /// Adds a single-sequence session over one of the model's decode graphs, as an <see cref="Llm.LlmModel"/> view of the model compiles it
    /// (<c>LlmModel.CreateSession</c>, #2469): the KV cache of <paramref name="contextLength"/> positions and passes of <paramref name="batchTokens"/> rows
    /// (<see cref="Llm.LlmModel.EstimateSessionFootprint"/>).
    /// </summary>
    /// <param name="graph">The decode graph's name in the model's definition.</param>
    /// <param name="contextLength">The session's context, or null for a view's (<see cref="Llm.LlmModel.ViewContextLength"/>).</param>
    /// <param name="batchTokens">Rows of a prompt pass, or null for <see cref="TaskLoadOptions.MaxBatchTokens"/> (the automatic choice's most when that is 0).</param>
    public GraphFootprint HoldSession(string graph, int? contextLength = null, int? batchTokens = null)
    {
        var decode = model.Definition.Graph(graph);
        int rows = batchTokens ?? (model.Options.MaxBatchTokens > 0 ? model.Options.MaxBatchTokens : Llm.LlmModel.AutomaticMaxBatchTokens);
        var part = Weigh(decode, Llm.LlmModel.EstimateSessionFootprint(decode, contextLength ?? Llm.LlmModel.ViewContextLength(model), rows));
        _states += part.StateBytes;
        _activations += part.ActivationBytes;
        return this;
    }

    /// <summary>Adds bytes the client allocates outside compilations (device buffers of its own), as activations.</summary>
    /// <param name="bytes">The bytes.</param>
    public GraphFootprint HoldBytes(long bytes)
    {
        _activations += bytes;
        return this;
    }

    /// <summary>
    /// Adds stages of a request that run one after the other, each released before the next compiles: the state and activations of the largest
    /// stage (the sum of its graphs), the weights of all.
    /// </summary>
    /// <param name="stages">The stages, each the graphs (role, graph, fixed sizes or null) it holds at once.</param>
    public GraphFootprint Largest(IEnumerable<IEnumerable<(string Role, string Graph, IReadOnlyDictionary<string, long>? Dimensions)>> stages)
    {
        long largest = 0;
        foreach (var stage in stages)
        {
            long bytes = 0;
            foreach (var (role, graph, dimensions) in stage)
            {
                var part = Part(role, graph, dimensions);
                bytes += part.StateBytes + part.ActivationBytes;
            }

            largest = Math.Max(largest, bytes);
        }

        _activations += largest;
        return this;
    }

    private ModelFootprint Part(string role, string graph, IReadOnlyDictionary<string, long>? dimensions)
    {
        var resolved = model.ResolveComponent(role, graph, dimensions);
        return Weigh(resolved, model.EstimateResolved(role, resolved));
    }

    /// <summary>Counts the weights of <paramref name="resolved"/> not seen before (their share of <paramref name="part"/>'s weights).</summary>
    private ModelFootprint Weigh(ComputeGraph resolved, ModelFootprint part)
    {
        long stored = 0;
        long added = 0;
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var node in resolved.Nodes)
        {
            foreach (var value in node.Inputs)
            {
                if (value.Weight is { } weight && names.Add(weight.Name))
                {
                    stored += weight.ByteSize;
                    if (_seen.Add(weight.Name))
                    {
                        added += weight.ByteSize;
                    }
                }
            }
        }

        _weights += stored == 0 ? 0 : (long)((double)part.WeightBytes * added / stored);
        return part;
    }
}
