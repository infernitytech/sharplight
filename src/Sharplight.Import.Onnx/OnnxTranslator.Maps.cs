using Sharplight.Graph;

namespace Sharplight.Import.Onnx;

// Maps (ai.onnx.ml ZipMap, CastMap, DictVectorizer). Like sequences they exist only in the translator: a map is its keys and its values,
// two 1-D tensors of one length (TranslatedTensor.MapKeys / MapValues), and a sequence of maps that share their keys (ZipMap's output) is
// the keys and the values stacked as [N, C]. A map graph input is two inputs and a map graph output two outputs
// (OnnxGraphAdapter.MapKeysName / MapValuesName). The map ops become ordinary IR on those tensors; keys known at import resolve into
// constant gathers, runtime keys into comparisons. Semantics follow onnxruntime, the reference the converters target.
internal sealed partial class OnnxTranslator
{
    private static readonly HashSet<string> s_mapOps = ["ZipMap", "CastMap", "DictVectorizer"];

    /// <summary>Translates an ai.onnx.ml map op; returns false for other nodes.</summary>
    private bool TryMapOp(OnnxNode n, TranslatedTensor?[] ins)
    {
        if (n.Domain != "ai.onnx.ml" || !s_mapOps.Contains(n.OpType))
        {
            if (ins.Any(t => t is { HasMaps: true }) && n.OpType is not ("Identity" or "SequenceAt" or "SequenceLength" or "Optional" or "OptionalGetElement" or "OptionalHasElement"))
            {
                throw new NotSupportedException($"{n.OpType} of a map value");
            }

            return false;
        }

        _env[n.Outputs[0]] = n.OpType switch
        {
            "ZipMap" => ZipMap(n, ins),
            "CastMap" => CastMap(n, ins),
            _ => DictVectorizer(n, ins),
        };
        return true;
    }

    /// <summary>A map graph input: its keys and values inputs (<see cref="OnnxGraphAdapter.MapKeysName"/>), of the length the keys' input shape gives.</summary>
    private TranslatedTensor DeclareMapInput(OnnxValueInfo info)
    {
        string keysName = OnnxGraphAdapter.MapKeysName(info.Name), valuesName = OnnxGraphAdapter.MapValuesName(info.Name);
        if (info.ElemType is not (OnnxType.Int64 or OnnxType.String) || info.Element is not { Kind: OnnxValueKind.Tensor } valueType)
        {
            throw new NotSupportedException($"Graph input '{info.Name}' is a map of type {info}; only maps from int64 or string keys to tensor values are supported.");
        }

        var shape = _opts.InputShapes.GetValueOrDefault(keysName) is { Length: 1 } dims ? dims : throw new NotSupportedException(
            $"Graph input '{info.Name}' is a map; give its length through OnnxImportOptions.InputShapes[\"{keysName}\"] = [length].");
        _opts.InputShapes.TryAdd(valuesName, shape);
        var keys = DeclareTensorInput(new OnnxValueInfo { Name = keysName, ElemType = info.ElemType, Shape = [new OnnxDim(shape[0], null)] });
        var values = DeclareTensorInput(new OnnxValueInfo { Name = valuesName, ElemType = valueType.ElemType, Shape = [new OnnxDim(shape[0], null)] });
        return TranslatedTensor.Map(keys, values);
    }

    /// <summary>Map <paramref name="position"/> of a stacked sequence of maps: the shared keys and one row of the values.</summary>
    private TranslatedTensor MapAt(TranslatedTensor seq, TranslatedTensor position)
    {
        if (!seq.Stacked)
        {
            throw new NotSupportedException("SequenceAt of a map");
        }

        var row = Synthetic("Gather", [seq.MapValues!, position], IntAttribute("axis", 0));
        return TranslatedTensor.Map(seq.MapKeys!, row);
    }

    /// <summary>The number of maps in a stacked sequence of maps (a symbolic count encoded as by <see cref="SymbolicInts"/>).</summary>
    private static long MapCount(TranslatedTensor seq)
        => !seq.Stacked ? throw new NotSupportedException("SequenceLength of a map")
            : seq.MapValues!.IsConst ? seq.MapValues.C!.Dims[0] : SymbolicInts.Encode(seq.MapValues.V!.Shape[0]);

    /// <summary>ZipMap: the rows of x ([N, C], or [C] as one row) as a sequence of maps from the class labels to the row's values.</summary>
    private TranslatedTensor ZipMap(OnnxNode n, TranslatedTensor?[] ins)
    {
        var x = Element(ins[0], 0);
        if (OnnxRank(x) == 1)
        {
            x = Synthetic("Unsqueeze", [x], IntsAttribute("axes", 0));
        }
        else if (OnnxRank(x) != 2)
        {
            throw new NotSupportedException($"ZipMap of a rank-{OnnxRank(x)} tensor (expects [N, C])");
        }

        var keys = MapKeyAttribute(n, "classlabels_int64s", "classlabels_strings")
            ?? throw new InvalidDataException("ZipMap needs classlabels_int64s or classlabels_strings");
        long classes = StaticExtent(x, 1) ?? throw new NotSupportedException("ZipMap of a symbolic number of classes");
        if (classes != keys.Count)
        {
            throw new InvalidDataException($"ZipMap of {classes} columns with {keys.Count} class labels");
        }

        return TranslatedTensor.StackedMaps(TranslatedTensor.Const(keys), x);
    }

    /// <summary>
    /// DictVectorizer: the map's values at the positions of its keys in the vocabulary, as [1, V]; vocabulary entries the map lacks are 0.
    /// </summary>
    private TranslatedTensor DictVectorizer(OnnxNode n, TranslatedTensor?[] ins)
    {
        var map = MapInput(ins, "DictVectorizer");
        var vocabulary = MapKeyAttribute(n, "int64_vocabulary", "string_vocabulary") ?? throw new InvalidDataException("DictVectorizer needs a vocabulary");
        var keys = map.MapKeys!;
        var values = map.MapValues!;
        int valueType = MapElemType(values);
        if (valueType == OnnxType.String)
        {
            throw new NotSupportedException("DictVectorizer of string values");
        }

        long length = MapLength(map);
        var zero = TranslatedTensor.Const(ZeroConst(valueType));
        if (keys.IsConst)
        {
            // Each vocabulary entry gathers its value, or the zero appended after the values.
            var positions = KeyPositions(keys.C!);
            object[] entries = vocabulary.Strings is { } entryStrings ? [.. entryStrings] : [.. vocabulary.Ints().Select(k => (object)k)];
            long[] index = [.. entries.Select(entry => positions.TryGetValue(entry, out int i) ? i : length)];
            var padded = Synthetic("Concat", [values, Synthetic("Unsqueeze", [zero], IntsAttribute("axes", 0))], IntAttribute("axis", 0));
            var picked = Synthetic("Gather", [padded, IntsConst(index)], IntAttribute("axis", 0));
            return Synthetic("Unsqueeze", [picked], IntsAttribute("axes", 0));
        }

        // Runtime keys: the vocabulary position of every key (-1 when absent), compared with every position.
        var vocabularyKeys = vocabulary.Strings is { } words ? (object)words : vocabulary.Ints().Select(v => (double)v).ToArray();
        var keyPosition = TranslatedTensor.Dyn(Lookup(keys, MapElemType(keys), vocabularyKeys, Enumerable.Range(0, (int)vocabulary.Count).Select(j => (double)j).ToArray(),
            OnnxType.Int64, -1L, Nm(n) + ".position"));
        keyPosition.ElemType = OnnxType.Int64;
        var hit = Synthetic("Equal", [Synthetic("Unsqueeze", [keyPosition], IntsAttribute("axes", 1)), RowConst([.. Enumerable.Range(0, (int)vocabulary.Count).Select(j => (long)j)])]);
        var spread = Synthetic("Where", [hit, Synthetic("Unsqueeze", [values], IntsAttribute("axes", 1)), zero]);
        return Synthetic("ReduceSum", [spread], IntsAttribute("axes", 0), IntAttribute("keepdims", 1));
    }

    /// <summary>
    /// CastMap: the values of a map from int64 keys, converted by <c>cast_to</c>, as [1, L] in ascending key order (DENSE) or as
    /// [1, max_map] with value k at column k (SPARSE; columns without a key are 0, or "0" for strings, as in onnxruntime).
    /// </summary>
    private TranslatedTensor CastMap(OnnxNode n, TranslatedTensor?[] ins)
    {
        var map = MapInput(ins, "CastMap");
        if (MapElemType(map.MapKeys!) != OnnxType.Int64)
        {
            throw new NotSupportedException("CastMap of a map with string keys");
        }

        int to = n.Str("cast_to", "TO_FLOAT") switch
        {
            "TO_FLOAT" => OnnxType.Float,
            "TO_STRING" => OnnxType.String,
            "TO_INT64" => OnnxType.Int64,
            var other => throw new NotSupportedException($"CastMap cast_to {other}"),
        };
        var values = MapElemType(map.MapValues!) == to ? map.MapValues! : Synthetic("Cast", [map.MapValues!], IntAttribute("to", to));
        var keys = map.MapKeys!;
        long length = MapLength(map);
        bool sparse = n.Str("map_form", "DENSE") switch
        {
            "DENSE" => false,
            "SPARSE" => true,
            var other => throw new NotSupportedException($"CastMap map_form {other}"),
        };
        long columns = sparse ? n.Int("max_map", 1) : length;
        TranslatedTensor index;
        if (keys.IsConst)
        {
            long[] k = keys.C!.Ints();
            var positions = KeyPositions(keys.C!);
            index = sparse
                ? IntsConst([.. Enumerable.Range(0, (int)columns).Select(c => positions.TryGetValue((long)c, out int i) ? i : length)])
                : IntsConst([.. Enumerable.Range(0, k.Length).OrderBy(i => k[i]).Select(i => (long)i)]);
        }
        else
        {
            index = sparse ? SparseIndex(keys, length, columns) : AscendingOrder(keys, length);
        }

        if (to == OnnxType.String && !values.IsConst)
        {
            return StringMapGather(values, index, sparse, Nm(n));
        }

        if (sparse)
        {
            var fill = TranslatedTensor.Const(to == OnnxType.String ? OnnxConst.FromStrings([1], ["0"]) : ZeroConst(to).Reshaped([1]));
            values = Synthetic("Concat", [values, fill], IntAttribute("axis", 0));
        }

        return Synthetic("Unsqueeze", [Synthetic("Gather", [values, index], IntAttribute("axis", 0))], IntsAttribute("axes", 0));
    }

    /// <summary>
    /// Runtime string values picked by <paramref name="index"/> into [1, count] (the string ops have no ONNX Gather; the IR gather moves the
    /// string handles), with "0" appended for the SPARSE columns without a key.
    /// </summary>
    private TranslatedTensor StringMapGather(TranslatedTensor values, TranslatedTensor index, bool sparse, string name)
    {
        var source = StrValue(values, name + ".values");
        if (sparse)
        {
            source = Emit("Concat", [source, StrValue(TranslatedTensor.Const(OnnxConst.FromStrings([1], ["0"])), name + ".fill")], Attributes.From(("axis", 0L)));
        }

        var picked = Emit("GatherAxis", [source, Idx(index)], Attributes.From(("axis", 0L)), name);
        return TranslatedTensor.Dyn(Rs(picked, 1, picked.Shape[0].Fixed));
    }

    /// <summary>The permutation that sorts runtime keys ascending: order[r] = the key with r smaller keys (map keys are distinct).</summary>
    private TranslatedTensor AscendingOrder(TranslatedTensor keys, long length)
    {
        var smaller = Synthetic("Less", [Synthetic("Unsqueeze", [keys], IntsAttribute("axes", 0)), Synthetic("Unsqueeze", [keys], IntsAttribute("axes", 1))]);
        var rank = Synthetic("ReduceSum", [Synthetic("Cast", [smaller], IntAttribute("to", OnnxType.Int64))], IntsAttribute("axes", 1), IntAttribute("keepdims", 0));
        var iota = Iota(length);
        var at = Synthetic("Equal", [Synthetic("Unsqueeze", [rank], IntsAttribute("axes", 0)), Synthetic("Unsqueeze", [iota], IntsAttribute("axes", 1))]);
        var picked = Synthetic("Where", [at, Synthetic("Unsqueeze", [iota], IntsAttribute("axes", 0)), IntsConst(0)]);
        return Synthetic("ReduceSum", [picked], IntsAttribute("axes", 1), IntAttribute("keepdims", 0));
    }

    /// <summary>For each column c below <paramref name="columns"/>, the position of key c among the runtime keys, else <paramref name="length"/>.</summary>
    private TranslatedTensor SparseIndex(TranslatedTensor keys, long length, long columns)
    {
        var at = Synthetic("Equal", [Synthetic("Unsqueeze", [keys], IntsAttribute("axes", 0)), Synthetic("Unsqueeze", [Iota(columns)], IntsAttribute("axes", 1))]);
        var offset = Synthetic("Where", [at, RowConst([.. Enumerable.Range(0, (int)length).Select(i => i - length)]), IntsConst(0)]);
        var sum = Synthetic("ReduceSum", [offset], IntsAttribute("axes", 1), IntAttribute("keepdims", 0));
        return Synthetic("Add", [sum, IntsConst(length)]);
    }

    private static TranslatedTensor Iota(long count) => IntsConst([.. Enumerable.Range(0, (int)count).Select(i => (long)i)]);

    /// <summary>A constant int64 row [1, count].</summary>
    private static TranslatedTensor RowConst(long[] values) => TranslatedTensor.Const(OnnxConst.FromInts(OnnxType.Int64, [1, values.Length], values));

    private static OnnxConst ZeroConst(int elemType)
        => OnnxType.IsFloat(elemType) ? OnnxConst.FromFloats(elemType, [], [0]) : OnnxConst.FromInts(elemType, [], [0]);

    /// <summary>The map input of a map op (a single map, not a sequence of maps).</summary>
    private static TranslatedTensor MapInput(TranslatedTensor?[] ins, string op)
        => ins[0] is { HasMaps: true, Stacked: false } map ? map : throw new NotSupportedException($"{op} expects a map input");

    /// <summary>The number of entries of a map (its keys must have a static length).</summary>
    private static long MapLength(TranslatedTensor map)
        => map.MapKeys!.IsConst ? map.MapKeys.C!.Count : StaticExtent(map.MapKeys, 0) ?? throw new NotSupportedException("a map of a symbolic length");

    /// <summary>The ONNX element type of map keys or values (strings included).</summary>
    private static int MapElemType(TranslatedTensor t) => IsStringTensor(t) ? OnnxType.String : ElemTypeOf(t);

    /// <summary>The int64 or string keys of an attribute pair (<c>*_int64s</c> / <c>*_strings</c>) as a 1-D constant, or null when neither is set.</summary>
    private static OnnxConst? MapKeyAttribute(OnnxNode n, string ints, string strings)
        => n.Ints(ints) is { Length: > 0 } values ? OnnxConst.FromInts(OnnxType.Int64, [values.Length], values)
            : n.Attributes.TryGetValue(strings, out var s) && s.Strings.Count > 0 ? OnnxConst.FromStrings([s.Strings.Count], [.. s.Strings])
            : null;

    /// <summary>The position of every key (a string or a boxed long) of a constant 1-D key tensor.</summary>
    private static Dictionary<object, int> KeyPositions(OnnxConst keys)
    {
        var positions = new Dictionary<object, int>();
        object[] all = keys.Strings is { } strings ? [.. strings] : [.. keys.Ints().Select(k => (object)k)];
        for (int i = 0; i < all.Length; i++)
        {
            positions.TryAdd(all[i], i);
        }

        return positions;
    }
}
