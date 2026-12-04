namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Options for the Hugging Face importer; configured with <c>services.AddHuggingFaceImporter(options => ...)</c> or
/// Microsoft.Extensions.Options.
/// </summary>
public sealed class HuggingFaceImportOptions
{
    /// <summary>
    /// Map multi-token-prediction (<c>mtp.*</c>) weights to canonical <c>mtp.*</c> names and report
    /// <c>mtp.layer_count</c>. Disable to get exactly the trunk, e.g. to mirror a GGUF converted without MTP.
    /// Default: true.
    /// </summary>
    public bool IncludeMultiTokenPredictionLayers { get; set; } = true;

    /// <summary>
    /// Store the output head (<c>lm_head</c>, or the tied token embedding) of a quantized checkpoint as Q8_0 when the checkpoint keeps it in
    /// 16 or 32 bits while other matrix weights are quantized (W4A16, FP8, NVFP4, GPTQ, AWQ, ...), as llama.cpp's converted GGUFs do: the head
    /// is read in full at every decode step, and 16-bit heads of large vocabularies take a large share of it (Gemma 4 E4B W4A16: 1.34 GB of
    /// bf16, a third of the step). The logits change at Q8_0 rounding level. Default: true; <c>SHARPLIGHT_HF_QUANTIZED_HEAD=0|1</c> overrides
    /// it for the process (#1314).
    /// </summary>
    public bool QuantizeOutputHead { get; set; } = true;

    /// <summary>The default options (shared; never modified).</summary>
    internal static HuggingFaceImportOptions Default { get; } = new();
}
