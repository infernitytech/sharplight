namespace Sharplight.Import.Onnx;

/// <summary>
/// How a graph output's IR tensor maps to the ONNX tensor when the two differ. Only the outermost IR dimension may be symbolic, so an ONNX
/// output whose data-dependent extent sits on an inner axis is stored with that extent moved to the front: StringNormalizer of
/// <c>[1, C]</c> yields IR <c>[count]</c> behind a unit dim, NonZero yields IR <c>[count, rank]</c> for ONNX <c>[rank, count]</c>, Unique
/// along an inner axis yields its slices along the outer IR axis. The ONNX tensor is <see cref="LeadingUnits"/> unit dims prepended to
/// the IR tensor, then transposed by <see cref="Permutation"/>. Listed under <see cref="OnnxGraphAdapter.OutputLayoutsProperty"/>.
/// </summary>
/// <param name="LeadingUnits">Unit dims in front of the IR shape.</param>
/// <param name="Permutation">ONNX axis <c>i</c> is axis <c>Permutation[i]</c> of the IR shape with the unit dims prepended; empty: no transpose.</param>
public sealed record OnnxOutputLayout(int LeadingUnits, IReadOnlyList<int> Permutation)
{
    /// <summary>
    /// Dynamic symbols whose product is the outermost IR dimension and whose values are the leading ONNX dimensions (an ImageDecoder of
    /// data-dependent size: IR <c>[height · width, channels]</c>, ONNX <c>[height, width, channels]</c>); null when the outermost dimension
    /// maps to one ONNX dimension. The elements need no reordering. The run publishes the values in <c>RunParameters.Symbols</c>: use
    /// <see cref="OnnxShape(ReadOnlySpan{long}, IReadOnlyDictionary{string, long})"/> for such an output.
    /// </summary>
    public IReadOnlyList<string>? OuterSymbols { get; init; }

    /// <summary>The ONNX shape of an output whose IR tensor has shape <paramref name="irShape"/>.</summary>
    /// <param name="irShape">The resolved IR shape (as reported by the compiled model).</param>
    /// <returns>The ONNX shape.</returns>
    /// <exception cref="InvalidOperationException">The layout has <see cref="OuterSymbols"/>, whose values this overload lacks.</exception>
    public long[] OnnxShape(ReadOnlySpan<long> irShape)
    {
        if (OuterSymbols is not null)
        {
            throw new InvalidOperationException("this output's ONNX shape depends on the run's symbols (OuterSymbols); pass RunParameters.Symbols");
        }

        long[] expanded = Expanded(irShape);
        return Permutation.Count == 0 ? expanded : [.. Permutation.Select(p => expanded[p])];
    }

    /// <summary>The ONNX shape of an output whose IR tensor has shape <paramref name="irShape"/>, for any layout.</summary>
    /// <param name="irShape">The resolved IR shape (as reported by the compiled model).</param>
    /// <param name="symbols">The symbols of the run that produced the output (<c>RunParameters.Symbols</c>).</param>
    /// <returns>The ONNX shape.</returns>
    /// <exception cref="KeyNotFoundException">A symbol of <see cref="OuterSymbols"/> was not published by the run.</exception>
    public long[] OnnxShape(ReadOnlySpan<long> irShape, IReadOnlyDictionary<string, long> symbols)
    {
        if (OuterSymbols is null)
        {
            return OnnxShape(irShape);
        }

        return [.. OuterSymbols.Select(s => symbols[s]), .. irShape[1..]];
    }

    /// <summary>Reorders the row-major elements of an IR output into the row-major order of the ONNX tensor.</summary>
    /// <typeparam name="T">Element type.</typeparam>
    /// <param name="data">The IR output's elements.</param>
    /// <param name="irShape">The resolved IR shape.</param>
    /// <returns>The ONNX tensor's elements (a copy).</returns>
    public T[] ToOnnx<T>(ReadOnlySpan<T> data, ReadOnlySpan<long> irShape)
    {
        long[] expanded = Expanded(irShape);
        if (Permutation.Count == 0)
        {
            return data.ToArray();
        }

        int rank = expanded.Length;
        var sourceStrides = new long[rank];
        long stride = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            sourceStrides[d] = stride;
            stride *= expanded[d];
        }

        long[] shape = OnnxShape(irShape);
        var result = new T[data.Length];
        var index = new long[rank];
        for (long i = 0; i < result.Length; i++)
        {
            long source = 0;
            for (int d = 0; d < rank; d++)
            {
                source += index[d] * sourceStrides[Permutation[d]];
            }

            result[i] = data[(int)source];
            for (int d = rank - 1; d >= 0; d--)
            {
                if (++index[d] < shape[d])
                {
                    break;
                }

                index[d] = 0;
            }
        }

        return result;
    }

    private long[] Expanded(ReadOnlySpan<long> irShape) => [.. Enumerable.Repeat(1L, LeadingUnits), .. irShape];
}
