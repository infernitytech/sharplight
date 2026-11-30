namespace Sharplight.Package;

/// <summary>
/// The architectures llama.cpp's quantizer treats specially (<c>llm_arch</c> checks in <c>tensor_allows_quantization</c> and
/// <c>llama_tensor_get_type_impl</c>), recognised from <see cref="Models.CanonicalKeys.SourceArchitecture"/> by
/// <see cref="QuantizationMixModel.ArchitectureOf"/>.
/// </summary>
internal enum QuantizationArchitecture
{
    /// <summary>No architecture-specific rule.</summary>
    Other,

    /// <summary>Falcon.</summary>
    Falcon,

    /// <summary>GLM-5-Next (<c>glm5-next</c>).</summary>
    Glm5Next,

    /// <summary>Raon-1 mini (<c>raon1</c>).</summary>
    Raon1Mini,

    /// <summary>Muse Spark (<c>muse-spark</c>).</summary>
    MuseSpark,

    /// <summary>Kimi K3.1 (<c>kimi-k31</c>).</summary>
    KimiK31,

    /// <summary>Xing 4.0 (<c>xing4_0</c>).</summary>
    Xing40,

    /// <summary>Metis 16 (<c>metis16</c>).</summary>
    Metis16,

    /// <summary>Hy4-flash (<c>hy_v4_flash</c>).</summary>
    HyV4Flash,

    /// <summary>Limite (<c>limite</c>).</summary>
    Limite,

    /// <summary>Inkling 2 and its loop variant (<c>inkling2</c>, <c>inkling2-loop</c>).</summary>
    Inkling2,

    /// <summary>ZAYA1 (<c>zaya1</c>).</summary>
    Zaya1,

    /// <summary>vLLM Decision 2.0 (<c>vllm-decision2</c>).</summary>
    VllmDecision2,
}
