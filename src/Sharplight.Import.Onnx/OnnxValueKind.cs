namespace Sharplight.Import.Onnx;

/// <summary>The kind of an ONNX value type (TypeProto).</summary>
internal enum OnnxValueKind
{
    /// <summary>No type stated.</summary>
    Unknown,

    /// <summary>A dense tensor.</summary>
    Tensor,

    /// <summary>A sequence of values of one element type.</summary>
    Sequence,

    /// <summary>An optional value: an element or nothing.</summary>
    Optional,

    /// <summary>A map from int64 or string keys to values of one type (its key type is the value info's element type).</summary>
    Map,
}
