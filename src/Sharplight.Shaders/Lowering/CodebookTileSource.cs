namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The codebook operands of a decoded codebook panel that the hand-written f16 GEMM can decode in its weight tile loads instead
/// (<c>gemm_f16_native.cu</c> H_CB, #1321): the 2-byte codes, the codebook and the per-row scales, with the macros of their types.
/// </summary>
/// <param name="Codes">The codes [rows, K / 8, 1] (2 bytes each).</param>
/// <param name="Books">The codebook [1, size, 1, 8] (f16 or bf16).</param>
/// <param name="Scales">The per-row scales (f32, f16 or bf16).</param>
/// <param name="Macros">H_CB and its CB_S / CB_BF16 / CB_SCALE.</param>
/// <param name="MaxRows">The most rows of the batches the GEMM decodes the weights for (larger ones read the panel).</param>
internal sealed record CodebookTileSource(TensorRef Codes, TensorRef Books, TensorRef Scales, IReadOnlyDictionary<string, string> Macros, long MaxRows)
{
    /// <summary>
    /// The fewest rows of the GEMM launches that decode the weights themselves up to <see cref="MaxRows"/> (every launch reading the
    /// panel at those rows does), or null while none does; the panel's decode launch leaves those batches out.
    /// </summary>
    public long? FusedFrom { get; set; }

    /// <summary>True when batches of <paramref name="rows"/> rows need no decoded panel.</summary>
    public bool Fused(long rows) => !PanelRequired && FusedFrom is { } from && rows >= from && rows <= MaxRows;

    /// <summary>True when some launch reads the panel at every row count it serves (the panel is then decoded for every batch).</summary>
    public bool PanelRequired { get; set; }
}
