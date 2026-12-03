namespace Sharplight.Package;

/// <summary>How the graphs of a package read a weight (<see cref="PackageTools.Quantize"/>).</summary>
[Flags]
internal enum WeightUse
{
    /// <summary>Not read.</summary>
    None = 0,
    /// <summary>Weight operand of <c>MatMul</c> / <c>MatMulId</c>.</summary>
    Product = 1,
    /// <summary>Table operand of <c>Gather</c>.</summary>
    Table = 2,
    /// <summary>Any other operand.</summary>
    Other = 4,
}
