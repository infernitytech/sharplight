using Sharplight.Graph.Optimization;
using Sharplight.Models;

namespace Sharplight.Import.Onnx;

/// <summary>
/// Generic adapter that translates an ONNX graph (the parsed model carried in <see cref="ModelSource.FormatData"/>)
/// op-by-op into Sharplight's IR. See <c>OnnxTranslator</c> for the supported operator set.
/// </summary>
public sealed class OnnxGraphAdapter : IModelAdapter
{
    /// <summary>Name of the single graph produced.</summary>
    public const string MainGraph = "main";

    /// <summary>Symbol of the batch dimension; bind it via <c>CompileOptions.SymbolBounds["N"]</c>.</summary>
    public const string BatchSymbol = OnnxTranslator.BatchSymbol;

    /// <summary>Model definition property that records the batch symbol name.</summary>
    public const string BatchSymbolProperty = "onnx.batch_symbol";

    /// <summary>
    /// Model definition property listing the graph outputs whose IR tensor is laid out differently from the ONNX tensor: an
    /// <c>IReadOnlyDictionary&lt;string, OnnxOutputLayout&gt;</c> by output name (absent when there are none). Apply
    /// <see cref="OnnxOutputLayout.OnnxShape(ReadOnlySpan{long}, IReadOnlyDictionary{string, long})"/> and <see cref="OnnxOutputLayout.ToOnnx{T}"/> to such an output to get the ONNX tensor.
    /// </summary>
    public const string OutputLayoutsProperty = "onnx.output_layouts";

    /// <summary>
    /// The name of the graph input or output that carries element <paramref name="index"/> of an ONNX sequence value: a sequence graph
    /// input becomes one input per element (its length is given by <see cref="OnnxImportOptions.SequenceInputLengths"/>, the element
    /// shapes by <see cref="OnnxImportOptions.InputShapes"/> under these names), and a sequence graph output whose length is known at
    /// import one output per element. A sequence output whose length is only known at run time is one output under the sequence's own
    /// name holding the elements stacked along a new outermost axis. An empty optional output has no graph output.
    /// </summary>
    /// <param name="sequence">The ONNX name of the sequence value.</param>
    /// <param name="index">The element index.</param>
    /// <returns><c>sequence[index]</c>.</returns>
    public static string SequenceElementName(string sequence, int index) => $"{sequence}[{index}]";

    /// <summary>
    /// The name of the graph input or output that carries the keys (a 1-D int64 or string tensor) of an ONNX map value, whose values are
    /// under <see cref="MapValuesName"/> in the same order. A map graph input becomes these two inputs (their length is given by
    /// <see cref="OnnxImportOptions.InputShapes"/> under the keys' name). A sequence of maps that share their keys (ZipMap's output) is
    /// one keys output <c>[C]</c> and one values output <c>[N, C]</c> holding map <c>n</c> in row <c>n</c>.
    /// </summary>
    /// <param name="map">The ONNX name of the map (or sequence of maps) value.</param>
    /// <returns><c>map.keys</c>.</returns>
    public static string MapKeysName(string map) => $"{map}.keys";

    /// <summary>The name of the graph input or output that carries the values of an ONNX map value (see <see cref="MapKeysName"/>).</summary>
    /// <param name="map">The ONNX name of the map (or sequence of maps) value.</param>
    /// <returns><c>map.values</c>.</returns>
    public static string MapValuesName(string map) => $"{map}.values";

    /// <inheritdoc />
    public string Name => "onnx";

    /// <inheritdoc />
    public IReadOnlyList<string> Architectures { get; } = [OnnxImporter.ArchitectureName];

    ModelDefinition IModelAdapter.Build(ModelSourceSet sources, AdapterOptions options) => Build(sources.Primary, options.OptimizeGraphs, options.DisabledGraphPasses);

    /// <summary>
    /// Translates the model held by a source produced by <see cref="OnnxImporter"/> into a single-graph definition named
    /// <see cref="MainGraph"/>, then runs the graph optimization phase (<see cref="GraphOptimizer.PrepareForLoad"/>) unless
    /// <paramref name="optimizeGraphs"/> is false. The returned definition shares the source's weight mappings and takes over their ownership.
    /// </summary>
    /// <param name="source">A source created by <see cref="OnnxImporter.Open"/>.</param>
    /// <param name="optimizeGraphs">Whether to run the graph optimization phase (it is also skipped when <c>SHARPLIGHT_NO_GRAPH_OPT=1</c>).</param>
    /// <param name="disabledGraphPasses">
    /// Passes of the phase to leave out (<see cref="GraphPasses"/>; e.g. <see cref="GraphPasses.AttentionFusion"/> keeps attention written out
    /// with elementary ops, <see cref="GraphPasses.ProjectionMerge"/> keeps sibling projections separate), or <see langword="null"/>.
    /// </param>
    /// <exception cref="InvalidOperationException">The source carries no parsed ONNX model.</exception>
    /// <exception cref="NotSupportedException">The graph uses an unsupported operator, dynamic dimension or data type.</exception>
    /// <exception cref="InvalidDataException">The graph is malformed (cycles, undefined values, ...).</exception>
    public static ModelDefinition Build(ModelSource source, bool optimizeGraphs = true, IEnumerable<string>? disabledGraphPasses = null)
    {
        var model = source.FormatData as OnnxModel ?? throw new InvalidOperationException("ModelSource has no parsed ONNX model (FormatData).");
        var translator = new OnnxTranslator(model);
        var graph = translator.Translate(MainGraph);
        var definition = new ModelDefinition
        {
            Architecture = OnnxImporter.ArchitectureName,
            Name = model.Graph.Name,
            Weights = translator.Weights,
            Graphs = new Dictionary<string, Graph.ComputeGraph> { [MainGraph] = graph },
            Properties = translator.OutputLayouts.Count == 0
                ? new Dictionary<string, object> { [BatchSymbolProperty] = BatchSymbol }
                : new Dictionary<string, object> { [BatchSymbolProperty] = BatchSymbol, [OutputLayoutsProperty] = translator.OutputLayouts },
            SourceMetadata = source.Metadata,
            OwnedResources = source.OwnedResources,
        };
        return GraphOptimizer.PrepareForLoad(definition, optimizeGraphs, disabledPasses: disabledGraphPasses);
    }
}
