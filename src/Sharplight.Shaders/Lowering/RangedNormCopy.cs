namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A row-ranged f16 copy a row norm writes unscaled (#1147, see <see cref="RowNormKernelSource.RangedHalfOutputs"/>): its pass-2 output
/// index <paramref name="Half"/>, the index of the f32 value it copies (<paramref name="Source"/>) and of the reader-row flags
/// (<paramref name="Flags"/>), the norm rows per reader row (<paramref name="Group"/>), the readers' row length, the copy in the readers'
/// rows (with the scale words after them), the flags and the reader step row counts for which the norm writes it.
/// </summary>
internal sealed record RangedNormCopy(int Half, int Source, int Flags, long Group, long ReaderK, TensorRef Copy, TensorRef FlagsRef, Func<long, bool> Written);
