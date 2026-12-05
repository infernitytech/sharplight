namespace Sharplight.Import.Onnx;

/// <summary>
/// The integers behind a dequantized constant (#1743): its value is <c>(float)(code · (double)scale)</c> with <see cref="Codes"/> an int8 constant
/// of the same shape (the quantized values minus their zero point) and one scale per index of <see cref="Axis"/>, or one for the whole tensor.
/// Data movement (transpose, reshape) keeps it, so a weight that reaches a product as [N, K] with a scale per row becomes a
/// <see cref="Models.ScaledCodesWeightSource"/> whose codes the optimizer's int8 products read directly.
/// </summary>
/// <param name="Codes">The int8 codes, shaped like the value.</param>
/// <param name="Scales">One scale, or one per index of <paramref name="Axis"/>.</param>
/// <param name="Axis">The axis the scales run along (ignored for one scale).</param>
internal sealed record OnnxScaledCodes(OnnxConst Codes, float[] Scales, int Axis)
{
    /// <summary>The scale of each row of the value viewed as [Dims[0], rest], or <see langword="null"/> when the scales do not run along rows.</summary>
    public float[]? RowScales(long rows)
    {
        if (Scales.Length == 1)
        {
            return Enumerable.Repeat(Scales[0], checked((int)rows)).ToArray();
        }

        return Axis == 0 && Scales.LongLength == rows ? Scales : null;
    }

    /// <summary>The codes after a transpose of the value by <paramref name="perm"/>.</summary>
    public OnnxScaledCodes Transposed(int[] perm) => new(Codes.Transposed(perm), Scales, Scales.Length == 1 ? 0 : Array.IndexOf(perm, Axis));

    /// <summary>The codes after a reshape of the value to <paramref name="dims"/>, or <see langword="null"/> when the scales lose their axis.</summary>
    public OnnxScaledCodes? Reshaped(long[] oldDims, long[] dims)
    {
        if (Scales.Length == 1)
        {
            return new(Codes.Reshaped(dims), Scales, 0);
        }

        // The scales keep their axis when the dimensions up to it stay (a renamed constant, or the trailing dimensions merged / split).
        bool kept = Axis < oldDims.Length && Axis < dims.Length && oldDims.AsSpan(0, Axis + 1).SequenceEqual(dims.AsSpan(0, Axis + 1));
        return kept ? new(Codes.Reshaped(dims), Scales, Axis) : null;
    }
}
