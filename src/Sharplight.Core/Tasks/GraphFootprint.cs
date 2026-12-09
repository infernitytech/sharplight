using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Tasks;

/// <summary>
/// Adds up the estimates (<see cref="TaskModel.EstimateComponent"/>) of the graphs a task client holds at its peak, for
/// <see cref="ITaskClientFactory.EstimateFootprint"/> (#2449). Graphs the client keeps count their activations and state each (every compilation
/// has its own arena); graphs released before the next ones compile count as the largest of those stages. Weights count once by name: the graphs
/// of a model upload a weight once per device (<see cref="TaskModel.SharedWeights"/>), whether a graph is compiled at several sizes or two graphs read
/// one backbone. A graph's new weights count its estimate's share of them (devices that repack weights hold other bytes than the stored ones).
/// The pool granule every graph estimate carries (<see cref="PlacementPlanner.GranuleBytes"/>) counts once, since the partly empty pool block is
/// the device's, not a compilation's; what a compilation holds beyond its arena, the split partial buffers (<see cref="PlacementPlanner.SplitPartialBytes"/>),
/// counts per graph in its place, except the largest graph's, which the granule covers as in a single graph's estimate (#2512: the granule per
/// graph made small multi-graph clients 2-4 times their peak, whisper-tiny 740 MiB against 333).
/// </summary>
/// <param name="model">The model the graphs belong to, loaded with or without devices.</param>
internal sealed class GraphFootprint(TaskModel model)
{
    private readonly HashSet<string> _seen = new(StringComparer.Ordinal);
    private long _weights;
    private long _states;
    private long _activations;
    private bool _granule;
    private long _largestSplit;

    /// <summary>
    /// The weights once, the held graphs' state and activations, plus the largest of the released stages, and the granule once in place of the
    /// largest graph's split partials.
    /// </summary>
    public ModelFootprint Total => new(_weights, _states, _activations + (_granule ? PlacementPlanner.GranuleBytes - _largestSplit : 0));

    /// <summary>Adds a graph the client keeps compiled (at load, or from a request on).</summary>
    /// <param name="role">The component role.</param>
    /// <param name="graph">The component's graph.</param>
    /// <param name="dimensions">The fixed sizes the client compiles it with, or null for the built ones.</param>
    public GraphFootprint Hold(string role, string graph, IReadOnlyDictionary<string, long>? dimensions = null)
    {
        var (part, split) = Part(role, graph, dimensions);
        Add(part, split);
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
        var options = model.GraphEstimateOptions(graph, symbolBounds, maxTokens, contextLength);
        long split = PlacementPlanner.SplitPartialBytes(graph, options);
        Add(Weigh(graph, PlacementPlanner.Estimate(graph, options, model.Options.Devices), split), split);
        return this;
    }

    /// <summary>
    /// Adds a single-sequence session over one of the model's decode graphs, as an <see cref="Llm.LlmModel"/> view of the model compiles it
    /// (<c>LlmModel.CreateSession</c>, #2469): its KV cache of the view's context and passes of the view's batch rows
    /// (<see cref="Llm.LlmModel.EstimateSession"/>).
    /// </summary>
    /// <param name="graph">The decode graph's name in the model's definition.</param>
    public GraphFootprint HoldSession(string graph)
    {
        using var view = new Llm.LlmModel(model, leaveOpen: true);
        // The session's passes run the language model's GEMMs over many rows: its split partials count their bound.
        Add(Weigh(model.Definition.Graph(graph), view.EstimateSession(graph), PlacementPlanner.SplitPartialCapBytes), PlacementPlanner.SplitPartialCapBytes);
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
        long largestSplit = 0;
        foreach (var stage in stages)
        {
            long bytes = 0;
            long split = 0;
            foreach (var (role, graph, dimensions) in stage)
            {
                var (part, partSplit) = Part(role, graph, dimensions);
                bytes += part.StateBytes + part.ActivationBytes;
                split = Math.Max(split, partSplit);
            }

            if (bytes > largest)
            {
                largest = bytes;
                largestSplit = split;
            }
        }

        Add(new ModelFootprint(0, 0, largest), largestSplit);
        return this;
    }

    /// <summary>Adds a graph's (or stage's) state and activations, its split partials <paramref name="split"/> among them.</summary>
    private void Add(ModelFootprint part, long split)
    {
        _states += part.StateBytes;
        _activations += part.ActivationBytes;
        _largestSplit = Math.Max(_largestSplit, split);
    }

    private (ModelFootprint Part, long Split) Part(string role, string graph, IReadOnlyDictionary<string, long>? dimensions)
    {
        var resolved = model.ResolveComponent(role, graph, dimensions);
        var options = model.EstimateOptions(role, resolved);
        long split = PlacementPlanner.SplitPartialBytes(resolved, options);
        return (Weigh(resolved, PlacementPlanner.Estimate(resolved, options, model.Options.Devices), split), split);
    }

    /// <summary>
    /// Counts the weights of <paramref name="resolved"/> not seen before (their share of <paramref name="part"/>'s weights) and returns the part
    /// with <paramref name="splitPartials"/> in place of the granule (counted once in <see cref="Total"/>).
    /// </summary>
    private ModelFootprint Weigh(ComputeGraph resolved, ModelFootprint part, long splitPartials)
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
        _granule = true;
        return part with { ActivationBytes = Math.Max(0, part.ActivationBytes - PlacementPlanner.GranuleBytes) + splitPartials };
    }
}
