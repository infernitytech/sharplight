using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Onnx;

/// <summary>Translates a parsed ONNX graph into a Sharplight <see cref="ComputeGraph"/>.</summary>
internal sealed partial class OnnxTranslator
{
    /// <summary>Name of the symbolic outermost (batch) dimension.</summary>
    public const string BatchSymbol = "N";

    private readonly OnnxModel _model;
    private readonly OnnxGraph _graph;
    private readonly OnnxImportOptions _opts;
    private readonly Dictionary<string, WeightInfo> _weights = new(StringComparer.Ordinal);
    private readonly Dictionary<string, TranslatedTensor> _env = new(StringComparer.Ordinal);
    private Dictionary<(OnnxConst, string), Value> _constValues = new();
    private readonly HashSet<string> _usedNames = new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<OnnxNode>> _consumers = new(StringComparer.Ordinal);
    private readonly Dictionary<string, OnnxNode> _liveProducers = new(StringComparer.Ordinal);
    private readonly HashSet<OnnxNode> _skip = [];
    private readonly Dictionary<OnnxNode, IReadOnlyList<string>> _reads = [];
    private readonly HashSet<string> _graphOutputs;
    private readonly Dictionary<string, OnnxOutputLayout> _outputLayouts = new(StringComparer.Ordinal);
    private GraphBuilder _b = null!;
    private IDisposable? _groupScope;
    private int _groupIndex;
    private int _heavyInGroup;
    private int _anon;

    public OnnxTranslator(OnnxModel model)
    {
        _model = model;
        _graph = model.Graph;
        _opts = model.Options;
        _graphOutputs = _graph.Outputs.Select(o => o.Name).ToHashSet(StringComparer.Ordinal);
    }

    public IReadOnlyDictionary<string, WeightInfo> Weights => _weights;

    /// <summary>Graph outputs whose IR tensor is laid out differently from the ONNX tensor (see <see cref="OnnxOutputLayout"/>).</summary>
    public IReadOnlyDictionary<string, OnnxOutputLayout> OutputLayouts => _outputLayouts;
    public ComputeGraph Graph { get; private set; } = null!;
    public long Opset => _model.Opset();

    /// <summary>Translates the graph; call once per translator instance.</summary>
    public ComputeGraph Translate(string graphName)
    {
        _b = new GraphBuilder(graphName, n => _weights.GetValueOrDefault(n));

        var initializerNames = RegisterInitializers();
        var order = Order(_graph.Nodes, initializerNames, Reads);
        var live = Liveness(order);
        CheckSupport(live);
        IndexConsumers(live);

        NextGroup();
        foreach (var input in _graph.Inputs)
        {
            if (!initializerNames.Contains(input.Name))
            {
                DeclareInput(input);
            }
        }

        foreach (var node in live)
        {
            if (!_skip.Contains(node))
            {
                TranslateNode(node);
            }
        }

        foreach (var output in _graph.Outputs)
        {
            DeclareOutput(output);
        }

        _groupScope?.Dispose();
        return Graph = _b.Build();
    }

    /// <summary>Makes every initializer with data available as a constant; returns the names of all initializers.</summary>
    private HashSet<string> RegisterInitializers()
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var tensor in _graph.Initializers)
        {
            if (tensor.Source is null && tensor.Strings is null)
            {
                continue;
            }

            names.Add(tensor.Name);
            _env[tensor.Name] = TranslatedTensor.Const(OnnxConst.FromTensor(tensor));
        }

        return names;
    }

    /// <summary>Records which live node produces and which read each value (used for pattern fusions such as Conv + BatchNormalization and to detect unsupported optional outputs).</summary>
    private void IndexConsumers(List<OnnxNode> live)
    {
        foreach (var node in live)
        {
            foreach (var output in node.Outputs)
            {
                if (output != "")
                {
                    _liveProducers[output] = node;
                }
            }

            foreach (var input in Reads(node))
            {
                if (input == "")
                {
                    continue;
                }

                _usedNames.Add(input);
                if (!_consumers.TryGetValue(input, out var consumers))
                {
                    consumers = [];
                    _consumers[input] = consumers;
                }

                consumers.Add(node);
            }
        }
    }

    private void DeclareInput(OnnxValueInfo info)
    {
        if (info.Kind == OnnxValueKind.Optional)
        {
            if (_opts.AbsentInputs.Contains(info.Name))
            {
                _env[info.Name] = TranslatedTensor.None();
                return;
            }

            info = NamedType(info.Element, info.Name);
        }

        if (info.Kind == OnnxValueKind.Map)
        {
            _env[info.Name] = DeclareMapInput(info);
            return;
        }

        if (info.Kind == OnnxValueKind.Sequence)
        {
            int length = _opts.SequenceInputLengths.TryGetValue(info.Name, out var l) ? l : throw new NotSupportedException(
                $"Graph input '{info.Name}' is a sequence; give its length through OnnxImportOptions.SequenceInputLengths.");
            var element = info.Element is { Kind: OnnxValueKind.Tensor } e ? e : throw new NotSupportedException($"Graph input '{info.Name}' is a sequence of non-tensors.");
            var elements = Enumerable.Range(0, length).Select(k => DeclareTensorInput(NamedType(element, OnnxGraphAdapter.SequenceElementName(info.Name, k)))).ToList();
            _env[info.Name] = TranslatedTensor.Seq(elements);
            return;
        }

        _env[info.Name] = DeclareTensorInput(info);
    }

    /// <summary>A copy of a sequence's or optional's element type under the given name.</summary>
    private static OnnxValueInfo NamedType(OnnxValueInfo? type, string name)
        => type is null
            ? throw new NotSupportedException($"Graph input '{name}' has no element type.")
            : new OnnxValueInfo { Name = name, Kind = type.Kind, ElemType = type.ElemType, Shape = type.Shape, Element = type.Element };

    private TranslatedTensor DeclareTensorInput(OnnxValueInfo info)
    {
        if (info.Kind != OnnxValueKind.Tensor)
        {
            throw new NotSupportedException($"Graph input '{info.Name}' is a {info.Kind.ToString().ToLowerInvariant()} value.");
        }

        if (_opts.ConstantInputs.TryGetValue(info.Name, out var pinned))
        {
            long[] dims = _opts.InputShapes.GetValueOrDefault(info.Name) ?? info.Shape!.Select(d => d.Value ?? 1).ToArray();
            var constant = OnnxType.IsFloat(info.ElemType)
                ? OnnxConst.FromFloats(info.ElemType, dims, pinned, info.Name)
                : OnnxConst.FromInts(info.ElemType, dims, pinned.Select(v => (long)v).ToArray(), info.Name);
            return TranslatedTensor.Const(constant);
        }

        if (EmptyInputDims(info) is { } emptyDims)
        {
            return TranslatedTensor.Const(EmptyConst(info.ElemType, emptyDims, info.Name));
        }

        var shape = InputShape(info);
        if (info.ElemType == OnnxType.String)
        {
            // Strings travel as handles into the run's string heap (see StandardOps.Text).
            return TranslatedTensor.Dyn(_b.Input(info.Name, InputRole.Other, DataType.Str, shape));
        }

        // Integer inputs of every width travel as i32 and float inputs of every precision as f32 (see docs/onnx-support.md, "Types").
        bool isInt = OnnxType.IsInteger(info.ElemType);
        if (!OnnxType.IsFloat(info.ElemType) && !isInt && info.ElemType != OnnxType.Bool)
        {
            throw new NotSupportedException($"Graph input '{info.Name}' has type {OnnxType.Name(info.ElemType)}; only float, integer and bool inputs are supported.");
        }

        bool image = !isInt && shape.Rank == 4 && shape[1].Fixed is 1 or 3 or 4;
        var role = image ? InputRole.Media : isInt ? InputRole.TokenIds : InputRole.Other;
        var value = _b.Input(info.Name, role, isInt ? DataType.I32 : DataType.F32, shape);
        var tensor = TranslatedTensor.Dyn(value);
        tensor.ElemType = info.ElemType;
        if ((_opts.InputShapes.GetValueOrDefault(info.Name)?.Length ?? info.Shape?.Count) == 0)
        {
            tensor.Scalar = true;
        }

        return tensor;
    }

    /// <summary>Translates one node, adding the node identity to errors that do not carry it yet.</summary>
    private void TranslateNode(OnnxNode node)
    {
        try
        {
            HandleNode(node);
        }
        catch (Exception e) when (e is not NotSupportedException && e is not InvalidDataException)
        {
            throw new InvalidDataException($"Translating {node.OpType} node '{node.Name}' ({string.Join(", ", node.Outputs)}): {e.Message}", e);
        }
        catch (NotSupportedException e) when (!e.Message.Contains("node '"))
        {
            throw new NotSupportedException($"{node.OpType} node '{node.Name}' ({string.Join(", ", node.Outputs)}): {e.Message}", e);
        }
    }

    private void DeclareOutput(OnnxValueInfo output)
    {
        if (!_env.TryGetValue(output.Name, out var tensor))
        {
            throw new InvalidDataException($"Graph output '{output.Name}' is never produced.");
        }

        if (tensor.HasMaps)
        {
            DeclareTensorOutput(OnnxGraphAdapter.MapKeysName(output.Name), tensor.MapKeys!);
            DeclareTensorOutput(OnnxGraphAdapter.MapValuesName(output.Name), tensor.MapValues!);
            return;
        }

        if (tensor.Sequence is { } elements)
        {
            for (int k = 0; k < elements.Count; k++)
            {
                DeclareTensorOutput(OnnxGraphAdapter.SequenceElementName(output.Name, k), elements[k]);
            }

            return;
        }

        if (!tensor.IsNone)
        {
            DeclareTensorOutput(output.Name, tensor);
        }
    }

    private void DeclareTensorOutput(string name, TranslatedTensor tensor)
    {
        // A constant-folded output (Shape, Size, ConstantOfShape of pinned shapes, ...) is materialized as a constant and copied out.
        var source = tensor.V ?? (tensor.C!.Strings is not null ? StrValue(tensor, name + ".constant")
            : OnnxType.IsInteger(tensor.C.ElemType) ? Idx(tensor) : ConstValue(tensor.C, name + ".constant"));
        _b.Output(name, OutputCopy(source, name));
        int[] permutation = tensor.TransposedNonZero ? [1, 0] : tensor.OnnxPermutation ?? [];
        if (tensor.LeadingUnits > 0 || permutation.Length > 0)
        {
            _outputLayouts[name] = new OnnxOutputLayout(tensor.LeadingUnits, permutation);
        }
        else if (tensor.ImageSides is { } sides)
        {
            _outputLayouts[name] = new OnnxOutputLayout(0, []) { OuterSymbols = sides };
        }
    }

    // ---- inputs ------------------------------------------------------------------------------------
    /// <summary>
    /// The dims of a graph input pinned to a zero extent through <see cref="OnnxImportOptions.InputShapes"/>, else null. Such a tensor carries
    /// no data, so it is fully known at import: it becomes an empty constant, and its consumers fold. (A declared dim_value 0 is not a zero
    /// extent: exporters use it for unknown dims.)
    /// </summary>
    private long[]? EmptyInputDims(OnnxValueInfo vi)
    {
        var pinned = _opts.InputShapes.GetValueOrDefault(vi.Name);
        if (pinned is null || !pinned.Contains(0L))
        {
            return null;
        }

        return pinned.Any(d => d < 0)
            ? throw new NotSupportedException($"Graph input '{vi.Name}' has a zero extent and a symbolic batch ({string.Join(", ", pinned)}).")
            : pinned;
    }

    /// <summary>A constant without elements of the given ONNX type and shape.</summary>
    private static OnnxConst EmptyConst(int elemType, long[] dims, string name)
        => elemType == OnnxType.String ? OnnxConst.FromStrings(dims, [], name)
            : OnnxType.IsFloat(elemType) ? OnnxConst.FromFloats(elemType, dims, [], name)
            : OnnxConst.FromInts(elemType, dims, [], name);

    private Shape InputShape(OnnxValueInfo vi)
    {
        long[]? ov = _opts.InputShapes.GetValueOrDefault(vi.Name);
        int rank = ov?.Length ?? vi.Shape?.Count ?? throw new NotSupportedException($"Graph input '{vi.Name}' has no shape; supply one through OnnxImportOptions.InputShapes.");
        if (rank == 0)
        {
            return new Shape([(Dim)1L]);   // scalar inputs are carried as one-element vectors (numpy-style broadcasting makes them equivalent)
        }

        var dims = new Dim[rank];
        for (int i = 0; i < rank; i++)
        {
            long? fixedV = ov is not null ? (ov[i] > 0 ? ov[i] : null) : vi.Shape![i].IsKnown ? vi.Shape[i].Value : null;
            if (i == 0 && (_opts.ForceSymbolicBatch || fixedV is null))
            {
                dims[i] = Dim.Sym(BatchSymbol);
            }
            else if (fixedV is { } f)
            {
                dims[i] = f;
            }
            else
            {
                throw new NotSupportedException($"Graph input '{vi.Name}' has a dynamic dimension {i} ('{vi.Shape![i]}'); only the outermost (batch) dimension may be symbolic. Fix it via OnnxImportOptions.InputShapes.");
            }
        }
        return new Shape(dims);
    }

    // ---- scheduling / analysis -----------------------------------------------------------------------
    private static List<OnnxNode> Order(IReadOnlyList<OnnxNode> nodes, HashSet<string> initNames, Func<OnnxNode, IReadOnlyList<string>> reads)
    {
        // ONNX requires topological order, but be tolerant: Kahn's algorithm keeping the original order stable.
        var produced = new HashSet<string>(initNames, StringComparer.Ordinal);
        var producers = new HashSet<string>(StringComparer.Ordinal);
        foreach (var n in nodes)
        {
            foreach (var o in n.Outputs)
            {
                producers.Add(o);
            }
        }

        var result = new List<OnnxNode>(nodes.Count);
        var pending = new List<OnnxNode>(nodes);
        bool ok = true;
        foreach (var n in nodes)
        {
            if (reads(n).Any(i => i != "" && producers.Contains(i) && !produced.Contains(i)))
            {
                ok = false;
                break;
            }
            foreach (var o in n.Outputs)
            {
                produced.Add(o);
            }
        }
        if (ok)
        {
            return pending;
        }

        produced = new HashSet<string>(initNames, StringComparer.Ordinal);
        while (pending.Count > 0)
        {
            int before = pending.Count;
            for (int k = 0; k < pending.Count; k++)
            {
                var n = pending[k];
                if (reads(n).Any(i => i != "" && producers.Contains(i) && !produced.Contains(i)))
                {
                    continue;
                }

                result.Add(n);
                foreach (var o in n.Outputs)
                {
                    produced.Add(o);
                }

                pending.RemoveAt(k--);
            }
            if (pending.Count == before)
            {
                throw new InvalidDataException("The ONNX graph contains a cycle or an undefined value.");
            }
        }
        return result;
    }

    private List<OnnxNode> Liveness(List<OnnxNode> order)
    {
        var producer = new Dictionary<string, OnnxNode>(StringComparer.Ordinal);
        foreach (var n in order)
        {
            foreach (var o in n.Outputs)
            {
                if (o != "")
                {
                    producer[o] = n;
                }
            }
        }

        var live = new HashSet<OnnxNode>();
        var stack = new Stack<string>(_graph.Outputs.Select(o => o.Name));
        var seen = new HashSet<string>(StringComparer.Ordinal);
        while (stack.Count > 0)
        {
            var name = stack.Pop();
            if (!seen.Add(name) || !producer.TryGetValue(name, out var n))
            {
                continue;
            }

            if (!live.Add(n))
            {
                continue;
            }

            foreach (var i in Reads(n))
            {
                if (i != "")
                {
                    stack.Push(i);
                }
            }
        }
        return order.Where(live.Contains).ToList();
    }

    /// <summary>The values a node reads: its inputs and the enclosing-scope values its subgraphs capture (cached per node).</summary>
    private IReadOnlyList<string> Reads(OnnxNode n)
    {
        if (!_reads.TryGetValue(n, out var reads))
        {
            var captured = n.Attributes.Values.Where(a => a.G is not null).SelectMany(a => FreeVariables(a.G!)).Except(n.Inputs, StringComparer.Ordinal);
            _reads[n] = reads = [.. n.Inputs, .. captured.OrderBy(name => name, StringComparer.Ordinal)];
        }

        return reads;
    }

    private void CheckSupport(List<OnnxNode> live)
    {
        var bad = live.Where(n => !IsSupportedNode(n)).Select(n => n.Domain is "" or "ai.onnx" ? n.OpType : $"{n.Domain}.{n.OpType}")
            .Distinct().OrderBy(s => s, StringComparer.Ordinal).ToList();
        if (bad.Count > 0)
        {
            throw new NotSupportedException($"The ONNX model uses {bad.Count} unsupported operator type(s): {string.Join(", ", bad)}.");
        }
    }

    private static bool IsSupportedNode(OnnxNode n)
        => n.Domain is "" or "ai.onnx" ? IsSupported(n.OpType)
            : n.Domain == "ai.onnx.ml" ? s_mlOps.Contains(n.OpType)
            : n.Domain == "ai.onnx.preview" ? s_previewOps.Contains(n.OpType)
            : n.Domain == "ai.onnx.preview.training" ? s_trainingOps.Contains(n.OpType)
            : n.Domain == "com.microsoft" && (s_contribOps.Contains(n.OpType) || s_quantContrib.Contains(n.OpType) || s_contribAliases.Contains(n.OpType));

    // ---- group handling --------------------------------------------------------------------------------
    private void NextGroup()
    {
        _groupScope?.Dispose();
        _groupScope = _b.Group($"onnx.{_groupIndex++:D3}");
        _heavyInGroup = 0;
    }

    private void Heavy()
    {
        if (++_heavyInGroup >= Math.Max(1, _opts.GroupSize))
        {
            NextGroup();
        }
    }

    // ---- constants -> IR ---------------------------------------------------------------------------------
    internal const int MaxInlineConstElements = 4096;

    private Value AsValue(TranslatedTensor t, string? hint = null)
    {
        if (t.V is not null)
        {
            if (t.V.Type == DataType.F32)
            {
                return t.V;
            }

            return t.CachedValue ??= _b.Emit1("Cast", [t.V], Attributes.From(("type", "f32")));
        }
        return t.CachedValue ??= ConstValue(t.C!, hint);
    }

    private string UniqueWeightName(string baseName)
    {
        if (baseName == "")
        {
            baseName = $"const.{_anon++}";
        }

        if (!_weights.ContainsKey(baseName))
        {
            return baseName;
        }

        int i = 1;
        while (_weights.ContainsKey($"{baseName}#{i}"))
        {
            i++;
        }

        return $"{baseName}#{i}";
    }

    /// <summary>f32 IR value for a constant: a small graph Constant, or a (possibly zero-copy) Weight.</summary>
    private Value ConstValue(OnnxConst c, string? hint)
    {
        var dims = c.Rank == 0 ? [1L] : c.Dims;
        if (_constValues.TryGetValue((c, "f32"), out var cached))
        {
            return cached;
        }

        if (c.HasSymbols)
        {
            return _constValues[(c, "f32")] = SymbolicData(c, DataType.F32, hint);
        }

        var shape = new Shape(dims.Select(d => (Dim)d).ToArray());
        Value v;
        string name = c.Name != "" ? c.Name : hint ?? $"const.{_anon}";
        if (c.Count <= MaxInlineConstElements)
        {
            v = _b.Constant(name, DataType.F32, shape, c.F32Bytes());
        }
        else
        {
            var wname = UniqueWeightName(name);
            _weights[wname] = c.ElemType == OnnxType.Float && c.HasBackingSource
                ? new WeightInfo { Name = wname, Type = DataType.F32, Shape = shape, Source = c.Source! }
                : WeightInfo.Derived(wname, DataType.F32, shape, c.F32Bytes);
            v = _b.Weight(wname);
        }
        _constValues[(c, "f32")] = v;
        return v;
    }

    /// <summary>
    /// Weight value for matmul/conv: keeps f32/f16/bf16 storage (zero-copy when backed by the mapped file),
    /// otherwise converts to f32.
    /// </summary>
    private Value WeightValue(OnnxConst c, bool keepHalf, string? nameHint = null)
    {
        var shape = new Shape(c.Dims.Select(d => (Dim)d).ToArray());
        bool half = keepHalf && c.ElemType is OnnxType.Float16 or OnnxType.BFloat16;
        var key = (c, half ? "w:half" : "w:f32");
        if (_constValues.TryGetValue(key, out var cached))
        {
            return cached;
        }

        var wname = UniqueWeightName(c.Name != "" ? c.Name : nameHint ?? "");
        WeightInfo w;
        if ((c.ElemType == OnnxType.Float || half) && c.HasBackingSource)
        {
            w = new WeightInfo { Name = wname, Type = OnnxImporter.ToDataType(c.ElemType)!, Shape = shape, Source = c.Source! };
        }
        else if (c.ElemType == OnnxType.Float || half)
        {
            w = WeightInfo.Derived(wname, OnnxImporter.ToDataType(c.ElemType)!, shape, c.Bytes);
        }
        else
        {
            w = WeightInfo.Derived(wname, DataType.F32, shape, c.F32Bytes);
        }

        _weights[wname] = w;
        var v = _b.Weight(wname);
        _constValues[key] = v;
        return v;
    }

    // ---- node dispatch -------------------------------------------------------------------------------------
    private TranslatedTensor Get(string name)
        => _env.TryGetValue(name, out var t) ? t : throw new InvalidDataException($"ONNX value '{name}' is used before it is defined.");

    private void HandleNode(OnnxNode n)
    {
        n = Canonical(n);
        var ins = new TranslatedTensor?[n.Inputs.Count];
        for (int i = 0; i < ins.Length; i++)
        {
            ins[i] = n.Inputs[i] == "" ? null : Get(n.Inputs[i]);
        }

        if (TryMapOp(n, ins) || TrySequenceOp(n, ins))
        {
            return;
        }

        bool allConst = ins.All(t => t is null || t.IsConst);
        if (allConst && !BuildsSymbolicExtent(n, ins) && OnnxFold.ShouldFold(n, ins.Select(t => t?.C).ToList()))
        {
            var res = OnnxFold.Eval(n, ins.Select(t => t?.C).ToList());
            for (int i = 0; i < n.Outputs.Count && i < res.Count; i++)
            {
                if (n.Outputs[i] != "")
                {
                    var c = res[i];
                    _env[n.Outputs[i]] = TranslatedTensor.Const(c.Name == "" ? c.Reshaped(c.Dims, n.Outputs[i]) : c);
                }
            }

            return;
        }

        if (allConst && TryEmptyResult(n, ins))
        {
            return;
        }

        if (ins.Any(t => t is { TransposedNonZero: true }))
        {
            NonZeroConsumer(n, ins);
            return;
        }

        if (ins.Any(t => t is { ImageSides: not null }))
        {
            FlatImageConsumer(n, ins);
            return;
        }

        if (ins.Any(t => t is { OnnxPermutation: not null }))
        {
            throw new NotSupportedException($"{n.OpType} of a tensor whose data-dependent extent is on an inner axis (only graph outputs accept it)");
        }

        int leadingUnits = ins.Select(t => t?.LeadingUnits ?? 0).DefaultIfEmpty().Max();   // generators (RandomNormal) have no inputs
        bool indicesOnly = n.OpType == "Gather" && ins[0]!.LeadingUnits == 0 && n.Int("axis", 0) == 0;   // [1, count] indices into axis 0
        bool projection = n.OpType == "MatMul" && ins[0] is { V.Rank: >= 2 } && ins[1] is { IsConst: true, C.Rank: 2 };   // rows times a weight
        if (leadingUnits > 0 && !indicesOnly && !projection && !s_leadingUnitAware.Contains(n.OpType) && !s_unary.ContainsKey(n.OpType) && !s_binary.ContainsKey(n.OpType))
        {
            throw new NotSupportedException($"{n.OpType} of a tensor with unit dims in front of its symbolic dim");
        }

        Dynamic(n, ins);
        AssignElemTypes(n, ins);
        if (leadingUnits > 0 && !s_leadingUnitSetters.Contains(n.OpType))
        {
            foreach (var o in n.Outputs)
            {
                if (o != "" && _env.TryGetValue(o, out var r) && r.V is { } v && Sym(v))
                {
                    r.LeadingUnits = leadingUnits;
                }
            }
        }
        if (ins.Any(t => t is { Scalar: true }) && s_scalarPreserving.Contains(n.OpType) && ins.All(t => t is null || t.Scalar || (t.IsConst && t.C!.Count == 1)))
        {
            foreach (var o in n.Outputs)
            {
                if (o != "" && _env.TryGetValue(o, out var r) && !r.IsConst)
                {
                    r.Scalar = true;
                }
            }
        }
    }

    // Ops that accept tensors with leading unit dims (see TranslatedTensor.LeadingUnits) besides unary and binary elementwise ops;
    // the setters compute the leading units of their outputs themselves.
    private static readonly HashSet<string> s_leadingUnitAware = ["Identity", "Cast", "Unsqueeze", "Squeeze", "Shape", "Clip", "NonMaxSuppression", "NonZero", "ScatterND"];
    private static readonly HashSet<string> s_leadingUnitSetters = ["Unsqueeze", "Squeeze", "Shape", "NonMaxSuppression", "NonZero"];

    private static readonly HashSet<string> s_scalarPreserving =
        ["Cast", "Add", "Sub", "Mul", "Div", "Neg", "Abs", "Sqrt", "Exp", "Log", "Sin", "Cos", "Tanh", "Sigmoid", "Relu", "Identity", "Pow", "Floor", "Ceil", "Round"];

    private void SetDyn(OnnxNode n, int idx, Value v) => _env[n.Outputs[idx]] = TranslatedTensor.Dyn(v);

    private void CheckUnusedOutputs(OnnxNode n, int from)
    {
        for (int i = from; i < n.Outputs.Count; i++)
        {
            if (n.Outputs[i] != "" && (_usedNames.Contains(n.Outputs[i]) || _graphOutputs.Contains(n.Outputs[i])))
            {
                throw new NotSupportedException($"output #{i} ('{n.Outputs[i]}') is used but not supported.");
            }
        }
    }

    private static string Nm(OnnxNode n, int i = 0) => n.Outputs.Count > i && n.Outputs[i] != "" ? n.Outputs[i] : $"{n.OpType.ToLowerInvariant()}_{n.Name}";

    private static bool Sym(Value v) => v.Rank > 0 && v.Shape[0].IsSymbolic;
}
