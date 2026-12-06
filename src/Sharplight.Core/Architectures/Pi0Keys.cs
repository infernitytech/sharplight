namespace Sharplight.Architectures;

/// <summary>The hyper-parameter keys below <c>pi0.</c>.</summary>
internal static class Pi0Keys
{
    /// <summary>The camera names in the model's order (JSON array of strings; LeRobot's image features without the empty cameras).</summary>
    public const string Cameras = "cameras";

    /// <summary>The robot's state width (the dataset's; the model pads it to its own).</summary>
    public const string StateDim = "state_dim";

    /// <summary>The robot's action width (the model's actions are cropped to it).</summary>
    public const string ActionDim = "action_dim";

    /// <summary>The action chunk length (LeRobot's <c>chunk_size</c>).</summary>
    public const string Horizon = "chunk_size";

    /// <summary>Euler steps of the flow (<c>num_inference_steps</c>).</summary>
    public const string Steps = "num_steps";

    /// <summary>Shortest period of the timestep embedding.</summary>
    public const string MinPeriod = "min_period";

    /// <summary>Longest period of the timestep embedding.</summary>
    public const string MaxPeriod = "max_period";

    /// <summary>The prompt's longest token count.</summary>
    public const string MaxTokens = "tokenizer_max_length";

    /// <summary>
    /// The per-dataset statistics, JSON <c>{dataset: {state: {mode, mean, std, min, max, q01, q99, ...}, action: {...}}}</c> with mode
    /// <c>MEAN_STD</c>, <c>MIN_MAX</c>, <c>QUANTILES</c>, <c>QUANTILE10</c> or <c>IDENTITY</c> (LeRobot's normalization modes) and <c>eps</c>.
    /// </summary>
    public const string Statistics = "statistics";

    /// <summary>The decoders' query heads.</summary>
    public const string HeadCount = "head_count";

    /// <summary>The decoders' RMS norm epsilon.</summary>
    public const string NormEps = "norm_eps";

    /// <summary>The decoders' rotary base.</summary>
    public const string RopeBase = "rope_base";

    /// <summary>SigLIP's head width.</summary>
    public const string VisionHeadSize = "vision.head_size";

    /// <summary>SigLIP's LayerNorm epsilon.</summary>
    public const string VisionNormEps = "vision.norm_eps";

    /// <summary>The patch side.</summary>
    public const string PatchSize = "vision.patch_size";

    /// <summary>The square image side.</summary>
    public const string ImageSize = "vision.image_size";
}
