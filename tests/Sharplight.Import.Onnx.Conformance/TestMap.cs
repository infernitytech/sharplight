namespace Sharplight.Import.Onnx.Conformance;

/// <summary>A map of an ONNX test data set (MapProto): its keys and its values, two 1-D tensors in the same order.</summary>
/// <param name="Keys">The int64 or string keys.</param>
/// <param name="Values">The values.</param>
internal sealed record TestMap(TestTensor Keys, TestTensor Values)
{
    private const int StringKey = 8;

    /// <summary>MapProto: name = 1, key_type = 2, keys = 3 (repeated int64), string_keys = 4, values = 5 (a SequenceProto of the values).</summary>
    public static TestMap Parse(byte[] bytes)
    {
        var reader = new ProtoReader(bytes);
        int keyType = 0;
        var keys = new List<long>();
        var strings = new List<string>();
        List<TestTensor> values = [];
        while (reader.Next(out int field, out var wire))
        {
            if (field == 2 && wire == WireType.Varint)
            {
                keyType = (int)reader.ReadInt64();
            }
            else if (field == 3)
            {
                reader.ReadRepeatedInt64(wire, keys);
            }
            else if (field == 4 && wire == WireType.LengthDelimited)
            {
                strings.Add(reader.ReadString());
            }
            else if (field == 5 && wire == WireType.LengthDelimited)
            {
                values = TestValue.Load(reader.ReadBytes(out _).ToArray()).Elements?.ToList() ?? throw new NotSupportedException("a map whose values are not tensors");
            }
            else
            {
                reader.Skip(wire);
            }
        }

        var keyTensor = keyType == StringKey
            ? new TestTensor(OnnxType.String, [strings.Count], [], [.. strings])
            : new TestTensor(OnnxType.Int64, [keys.Count], [.. keys.Select(k => (double)k)]);
        return new TestMap(keyTensor, Concat(values));
    }

    /// <summary>The map's values (usually one scalar tensor per key) as one 1-D tensor.</summary>
    private static TestTensor Concat(List<TestTensor> values)
    {
        int type = values.Count == 0 ? OnnxType.Float : values[0].ElemType;
        long count = values.Sum(v => v.Elements);
        return type == OnnxType.String
            ? new TestTensor(type, [count], [], [.. values.SelectMany(v => v.Strings!)])
            : new TestTensor(type, [count], [.. values.SelectMany(v => v.Values)]);
    }
}
