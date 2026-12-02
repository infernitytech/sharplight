using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Import.Onnx.Conformance;

/// <summary>
/// Runs one ONNX backend node test (model.onnx + test_data_set_*) on a device: imports the model with the input shapes of the data set,
/// compiles it, feeds the inputs, and compares every output with the expected data.
/// </summary>
/// <remarks>
/// Sharplight's IR erases some ONNX element types (int64 travels as i32, double and float16 compute as f32, bool as 0/1), so values are
/// compared numerically: integer and bool outputs exactly, float outputs with <c>|a - e| &lt;= atol + rtol·|e|</c>, where rtol is at least
/// two units in the last place of a bfloat16 or float16 output (the reference rounds intermediate results to that precision, Sharplight
/// computes them in f32). A scalar and a one-element vector are the same shape. Float-to-integer Cast elements the spec leaves undefined
/// (out of range) are not compared (<see cref="UndefinedCastElements"/>).
/// </remarks>
internal static class NodeTestRunner
{
    public const double Rtol = 1e-3;
    public const double Atol = 1e-5;

    public static NodeTestOutcome Run(string testDirectory, IComputeDevice device, IComputeDevice? fallback)
    {
        string modelPath = Path.Combine(testDirectory, "model.onnx");
        var sets = Directory.GetDirectories(testDirectory, "test_data_set_*").OrderBy(d => d, StringComparer.Ordinal).ToList();
        var result = NodeTestOutcome.Passed;
        foreach (var set in sets)
        {
            var outcome = RunDataSet(modelPath, set, device, fallback);
            if (outcome.Status != NodeTestStatus.Pass)
            {
                return sets.Count > 1 ? outcome with { Message = $"{Path.GetFileName(set)}: {outcome.Message}" } : outcome;
            }

            result = result with
            {
                Pinned = outcome.Pinned.Length > 0 ? outcome.Pinned : result.Pinned,
                FallbackOps = [.. result.FallbackOps.Union(outcome.FallbackOps).Order(StringComparer.Ordinal)],
            };
        }

        return result;
    }

    private static NodeTestOutcome RunDataSet(string modelPath, string setDirectory, IComputeDevice device, IComputeDevice? fallback)
    {
        string[] pinnedNames = [];
        var bytes = File.ReadAllBytes(modelPath);
        OnnxModel model;
        try
        {
            model = OnnxParser.Parse(bytes);
        }
        catch (Exception e)
        {
            return new(NodeTestStatus.ImportFail, "parse: " + e.Message);
        }

        var initializers = model.Graph.Initializers.Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        var inputInfos = model.Graph.Inputs.Where(i => !initializers.Contains(i.Name)).ToList();
        var outputInfos = model.Graph.Outputs;
        if (inputInfos.Concat(outputInfos).FirstOrDefault(i => i.Kind != OnnxValueKind.Tensor && i.Innermost is null) is { } untyped)
        {
            return new(NodeTestStatus.HarnessUnsupported, $"'{untyped.Name}' is a sequence, optional or map without a tensor element type");
        }

        var values = new Dictionary<string, TestValue>(StringComparer.Ordinal);
        var expected = new List<TestValue>();
        try
        {
            for (int k = 0; File.Exists(Path.Combine(setDirectory, $"input_{k}.pb")); k++)
            {
                values[inputInfos[k].Name] = TestValue.Load(Path.Combine(setDirectory, $"input_{k}.pb"), inputInfos[k]);
            }

            for (int k = 0; File.Exists(Path.Combine(setDirectory, $"output_{k}.pb")); k++)
            {
                expected.Add(TestValue.Load(Path.Combine(setDirectory, $"output_{k}.pb"), outputInfos[k]));
            }
        }
        catch (Exception e) when (e is NotSupportedException or InvalidDataException)
        {
            return new(NodeTestStatus.HarnessUnsupported, e.Message);
        }

        // Sequence inputs are fed element by element (OnnxGraphAdapter.SequenceElementName), map inputs as their keys and values
        // (OnnxGraphAdapter.MapKeysName / MapValuesName); empty optional inputs are absent.
        var inputs = new Dictionary<string, TestTensor>(StringComparer.Ordinal);
        var owner = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (name, value) in values)
        {
            if (value is { Maps: not null, SingleMap: false })
            {
                return new(NodeTestStatus.HarnessUnsupported, $"input '{name}' is a sequence of maps");
            }

            var tensors = value.Elements?.Select((e, k) => (OnnxGraphAdapter.SequenceElementName(name, k), e))
                ?? (value.Maps is [var m] ? [(OnnxGraphAdapter.MapKeysName(name), m.Keys), (OnnxGraphAdapter.MapValuesName(name), m.Values)]
                    : value.Tensor is { } t ? [(name, t)] : []);
            foreach (var (tensorName, tensor) in tensors)
            {
                inputs[tensorName] = tensor;
                owner[tensorName] = name;
            }
        }

        // Sharplight compiles static shapes: inputs that define shapes, axes or other import-time parameters (Reshape targets, reduction
        // axes, pads, ...) are passed as tensors by the node tests but are initializers in real models. When the importer needs them as
        // constants, the test is retried with them pinned (OnnxImportOptions.ConstantInputs), first the integer inputs, then every input
        // but the first (float scales, bounds and weights), then every input (operators whose every operand defines the output shape,
        // such as a float Range). String inputs are never pinned.
        ComputeGraph? graph = null;
        IReadOnlyDictionary<string, OnnxOutputLayout> layouts = new Dictionary<string, OnnxOutputLayout>();
        string importError = "";
        int pinLevel = 0;
        for (; pinLevel <= 3 && graph is null; pinLevel++)
        {
            var pinned = inputs.Where(p => p.Value.Strings is null && pinLevel switch
            {
                0 => false,
                1 => !p.Value.IsFloat,
                2 => owner[p.Key] != inputInfos[0].Name,
                _ => true,
            }).ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);
            if (pinLevel > 0 && pinned.Count == 0)
            {
                continue;
            }

            var options = new OnnxImportOptions();
            foreach (var (name, value) in values)
            {
                if (value.IsNone)
                {
                    options.AbsentInputs.Add(name);
                }
                else if (value.Elements is { } elements)
                {
                    options.SequenceInputLengths[name] = elements.Count;
                }
            }

            foreach (var (name, tensor) in inputs)
            {
                options.InputShapes[name] = tensor.Dims;
                if (pinned.ContainsKey(name))
                {
                    options.ConstantInputs[name] = tensor.Values;
                }
            }

            var attempt = OnnxParser.Parse(bytes);
            attempt.Options = options;
            try
            {
                var definition = OnnxGraphAdapter.Build(OnnxImporter.FromModel(attempt, modelPath));
                graph = definition.Graph(OnnxGraphAdapter.MainGraph);
                if (definition.Properties.TryGetValue(OnnxGraphAdapter.OutputLayoutsProperty, out var property))
                {
                    layouts = (IReadOnlyDictionary<string, OnnxOutputLayout>)property;
                }
                pinnedNames = [.. pinned.Keys];
            }
            catch (Exception e)
            {
                importError = pinLevel == 0 ? Describe(e) : $"{Describe(e)} (with pinned inputs)";

                if (!NeedsConstant(e.Message))
                {
                    break;
                }
            }
        }

        if (graph is null)
        {
            return new(NodeTestStatus.ImportFail, importError);
        }

        CompiledModel compiled;
        try
        {
            compiled = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Fallback = fallback is null ? null : new DeviceSlot { Device = fallback },
                Compile = new CompileOptions { SymbolBounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = 1 } },
                DeviceReserveBytes = 16L << 20,
            });
        }
        catch (Exception e)
        {
            return new(NodeTestStatus.CompileFail, Describe(e));
        }

        string[] fallbackOps = fallback is null ? [] : [.. compiled.Plan.Segments
            .Where(s => ReferenceEquals(compiled.Plan.Slots[s.DeviceSlot].Device, fallback))
            .SelectMany(s => s.Nodes)
            .Select(n => n.Op.Name)
            .Distinct()
            .Order(StringComparer.Ordinal)];
        using (compiled)
        {
            var run = new RunParameters();
            run.Symbols[OnnxGraphAdapter.BatchSymbol] = 1;
            var actual = new Dictionary<string, (long[] Shape, double[] Values, string[]? Strings)>(StringComparer.Ordinal);
            try
            {
                foreach (var input in graph.Inputs)
                {
                    if (!inputs.TryGetValue(input.Name, out var tensor))
                    {
                        return new(NodeTestStatus.RunFail, $"no test data for graph input '{input.Name}'");
                    }

                    if (tensor.Strings is { } strings)
                    {
                        compiled.SetInput(input, strings);
                    }
                    else
                    {
                        compiled.SetInput(input, ElementCodec.Encode(input.Type, tensor.Values));
                    }
                }

                compiled.Run(run);
                foreach (var (name, value) in graph.Outputs)
                {
                    var shape = compiled.OutputShape(name, run);
                    long elements = shape.Aggregate(1L, (a, b) => a * b);
                    var layout = layouts.GetValueOrDefault(name);
                    if (value.Type == DataType.Str)
                    {
                        var strings = new string[elements];
                        compiled.GetOutput(name, strings.AsSpan());
                        actual[name] = layout is null ? (shape, [], strings) : (layout.OnnxShape(shape, run.Symbols), [], layout.ToOnnx<string>(strings, shape));
                        continue;
                    }

                    var buffer = new byte[value.Type.ByteSize(elements)];
                    compiled.GetOutput(name, buffer);
                    var decoded = ElementCodec.Decode(value.Type, buffer);
                    actual[name] = layout is null ? (shape, decoded, null) : (layout.OnnxShape(shape, run.Symbols), layout.ToOnnx<double>(decoded, shape), null);
                }
            }
            catch (Exception e)
            {
                return new(NodeTestStatus.RunFail, Describe(e));
            }

            bool[]? undefined = UndefinedCastElements(model.Graph, values);
            for (int k = 0; k < expected.Count; k++)
            {
                if (CompareValue(outputInfos[k].Name, expected[k], actual, k == 0 ? undefined : null) is { } mismatch)
                {
                    return new(NodeTestStatus.Wrong, mismatch);
                }
            }
        }

        return NodeTestOutcome.Passed with { Pinned = pinnedNames, FallbackOps = fallbackOps };
    }

    /// <summary>
    /// The output elements of a single float-to-integer <c>Cast</c> / <c>CastLike</c> node whose value the ONNX spec leaves undefined
    /// (Cast: "floating point to fixed point: undefined if OOR"): input elements that are NaN, infinite or out of the target type's
    /// range after truncation. The node tests take the expected value from numpy / ml_dtypes, whose result for those elements changed
    /// between ml_dtypes versions (wrap-around up to 0.5, 0 since 0.7), so they are not compared. Null for every other test.
    /// </summary>
    private static bool[]? UndefinedCastElements(OnnxGraph graph, Dictionary<string, TestValue> values)
    {
        if (graph.Nodes is not [{ OpType: "Cast" or "CastLike", Domain: "" or "ai.onnx" } node] || graph.Outputs.Count != 1
            || !values.TryGetValue(node.Inputs[0], out var input) || input.Tensor is not { IsFloat: true } source)
        {
            return null;
        }

        int to = graph.Outputs[0].ElemType;
        if (!OnnxType.IsInteger(to))
        {
            return null;
        }

        int bits = OnnxType.ElementBits(to);
        double min = OnnxType.IsUnsigned(to) ? 0 : -Math.Pow(2, bits - 1);
        double max = OnnxType.IsUnsigned(to) ? Math.Pow(2, bits) - 1 : Math.Pow(2, bits - 1) - 1;
        var undefined = new bool[source.Values.Length];
        for (int i = 0; i < undefined.Length; i++)
        {
            double v = source.Values[i];
            undefined[i] = !double.IsFinite(v) || Math.Truncate(v) < min || Math.Truncate(v) > max;
        }

        return undefined;
    }

    /// <summary>Import errors that pinning inputs to constants can resolve.</summary>
    private static bool NeedsConstant(string message)
        => message.Contains("compile-time constant", StringComparison.Ordinal)
            || message.Contains("data-dependent", StringComparison.Ordinal)
            || message.Contains("runtime-dependent", StringComparison.Ordinal)
            || message.Contains("runtime tensor", StringComparison.Ordinal)
            || message.Contains("upper bound", StringComparison.Ordinal)
            || message.Contains("Only the outermost dimension may be symbolic", StringComparison.Ordinal);

    /// <summary>
    /// Compares an expected output with the graph outputs: a tensor by its name, a sequence either element by element
    /// (<see cref="OnnxGraphAdapter.SequenceElementName"/>) or as one output stacking the elements, an empty optional by its absence.
    /// </summary>
    private static string? CompareValue(string name, TestValue expected, Dictionary<string, (long[] Shape, double[] Values, string[]? Strings)> actual,
        bool[]? undefined = null)
    {
        if (expected.Tensor is { } tensor)
        {
            return actual.TryGetValue(name, out var a) ? Compare(name, tensor, a.Shape, a.Values, a.Strings, undefined) : $"output '{name}' is missing";
        }

        if (expected.Maps is { } maps)
        {
            return CompareMaps(name, maps, expected.SingleMap, actual);
        }

        if (expected.Elements is not { } elements)
        {
            return actual.ContainsKey(name) || actual.ContainsKey(OnnxGraphAdapter.SequenceElementName(name, 0)) ? $"output '{name}' should be an empty optional" : null;
        }

        var produced = new List<(long[] Shape, double[] Values, string[]? Strings)>();
        if (actual.TryGetValue(name, out var stacked))
        {
            long count = stacked.Shape.Length == 0 ? 1 : stacked.Shape[0];
            int size = count == 0 ? 0 : stacked.Values.Length / (int)count;
            for (int k = 0; k < count; k++)
            {
                produced.Add(([.. stacked.Shape.Skip(1)], stacked.Values[(k * size)..((k + 1) * size)], null));
            }
        }
        else
        {
            for (int k = 0; actual.TryGetValue(OnnxGraphAdapter.SequenceElementName(name, k), out var element); k++)
            {
                produced.Add(element);
            }
        }

        if (produced.Count != elements.Count)
        {
            return $"output '{name}': sequence of {produced.Count} elements, expected {elements.Count}";
        }

        for (int k = 0; k < elements.Count; k++)
        {
            if (Compare(OnnxGraphAdapter.SequenceElementName(name, k), elements[k], produced[k].Shape, produced[k].Values, produced[k].Strings) is { } mismatch)
            {
                return mismatch;
            }
        }

        return null;
    }

    /// <summary>
    /// Compares a map, or a sequence of maps, with its keys and values outputs (<see cref="OnnxGraphAdapter.MapKeysName"/>): one map's keys
    /// [L] and values [L], or the keys [C] every map of a sequence shares and the values [N, C] (map n in row n). Maps compare by key, in
    /// any key order (onnxruntime returns sorted maps).
    /// </summary>
    private static string? CompareMaps(string name, IReadOnlyList<TestMap> maps, bool single,
        Dictionary<string, (long[] Shape, double[] Values, string[]? Strings)> actual)
    {
        if (!actual.TryGetValue(OnnxGraphAdapter.MapKeysName(name), out var keys) || !actual.TryGetValue(OnnxGraphAdapter.MapValuesName(name), out var values))
        {
            return $"output '{name}': no keys and values outputs";
        }

        long count = single ? 1 : values.Shape.Length == 2 ? values.Shape[0] : -1;
        if (count != maps.Count)
        {
            return $"output '{name}': {count} maps of values shape [{string.Join(", ", values.Shape)}], expected {maps.Count}";
        }

        string[] keyNames = keys.Strings ?? [.. keys.Values.Select(k => k.ToString(CultureInfo.InvariantCulture))];
        int width = keyNames.Length;
        for (int k = 0; k < maps.Count; k++)
        {
            var map = maps[k];
            string[] wantKeys = map.Keys.Strings ?? [.. map.Keys.Values.Select(v => v.ToString(CultureInfo.InvariantCulture))];
            if (wantKeys.Length != width || !wantKeys.Order(StringComparer.Ordinal).SequenceEqual(keyNames.Order(StringComparer.Ordinal)))
            {
                return $"output '{name}' map {k}: keys {{{string.Join(", ", keyNames)}}}, expected {{{string.Join(", ", wantKeys)}}}";
            }

            var column = keyNames.Select((key, i) => (key, i)).ToDictionary(p => p.key, p => p.i, StringComparer.Ordinal);
            for (int j = 0; j < width; j++)
            {
                int at = k * width + column[wantKeys[j]];
                bool same = map.Values.Strings is { } wantStrings
                    ? values.Strings is { } got && got[at] == wantStrings[j]
                    : Close(map.Values.Values[j], values.Values[at], map.Values.IsFloat, Rtol);
                if (!same)
                {
                    object gotValue = values.Strings is { } s ? s[at] : values.Values[at];
                    object wantValue = map.Values.Strings is { } w ? w[j] : map.Values.Values[j];
                    return $"output '{name}' map {k} [{wantKeys[j]}] = {gotValue}, expected {wantValue}";
                }
            }
        }

        return null;
    }

    private static string? Compare(string name, TestTensor expected, long[] shape, double[] values, string[]? strings, bool[]? undefined = null)
    {
        if (!SameShape(expected.Dims, shape))
        {
            return $"output '{name}': shape [{string.Join(", ", shape)}], expected [{string.Join(", ", expected.Dims)}]";
        }

        if (expected.Strings is not null || strings is not null)
        {
            // Strings compare exactly (ordinal).
            var want = expected.Strings ?? [];
            var got = strings ?? [];
            int first = Enumerable.Range(0, Math.Max(want.Length, got.Length)).FirstOrDefault(i => i >= want.Length || i >= got.Length || want[i] != got[i], -1);
            return first < 0 ? null
                : $"output '{name}' [{first}] = \"{(first < got.Length ? got[first] : "")}\", expected \"{(first < want.Length ? want[first] : "")}\"";
        }

        double rtol = expected.ElemType switch
        {
            OnnxType.BFloat16 => 1.0 / 64,
            OnnxType.Float16 => 1.0 / 512,
            _ => Rtol,
        };
        bool Differs(int i) => !(undefined is not null && i < undefined.Length && undefined[i]) && !Close(expected.Values[i], values[i], expected.IsFloat, rtol);
        for (int i = 0; i < values.Length; i++)
        {
            if (Differs(i))
            {
                int bad = Enumerable.Range(0, values.Length).Count(Differs);
                return $"output '{name}' [{i}] = {values[i]}, expected {expected.Values[i]} ({bad} of {values.Length} elements differ)";
            }
        }

        return null;
    }

    private static bool Close(double e, double a, bool isFloat, double rtol)
        => isFloat ? (double.IsNaN(e) && double.IsNaN(a)) || e == a || Math.Abs(a - e) <= Atol + rtol * Math.Abs(e) : a == e;

    private static bool SameShape(long[] expected, long[] actual)
    {
        static IEnumerable<long> Squeeze(long[] d) => d.Length == 0 ? [1] : d;
        return Squeeze(expected).SequenceEqual(Squeeze(actual));
    }

    private static string Describe(Exception e)
    {
        var text = new StringBuilder(e.GetType().Name).Append(": ").Append(e.Message);
        if (e.InnerException is { } inner && !e.Message.Contains(inner.Message, StringComparison.Ordinal))
        {
            text.Append(" -> ").Append(inner.GetType().Name).Append(": ").Append(inner.Message);
        }

        if (e is not NotSupportedException and not InvalidDataException)
        {
            text.Append(" @ ").Append(e.StackTrace?.Split('\n').FirstOrDefault()?.Trim());
        }

        return text.ToString();
    }
}
