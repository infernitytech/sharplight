using System.Text.Json.Serialization;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Hosting;

/// <summary>
/// One model of a host: what names it (name, path, kind, files, workers) plus its own tuning keys (<see cref="HostedModelTuning"/>); every unset key
/// falls back to <see cref="SharplightHostingOptions.Defaults"/>. Bound from a <c>models</c> entry of the hosting JSON / configuration or created in
/// code (<see cref="IModelHostManager.Register"/>).
/// </summary>
public sealed class HostedModelOptions : HostedModelTuning
{
    /// <summary>The name clients request (unique per host).</summary>
    public string Name { get; set; } = "";

    /// <summary>Model file or directory (<c>.slm</c>, <c>.gguf</c>, a Hugging Face checkpoint, ...).</summary>
    public string Path { get; set; } = "";

    /// <summary>What the model does; selects the loader (<see cref="Loaders.IHostedModelLoaderFactory"/>). JSON: <c>chat</c>, <c>embedding</c>, <c>reranker</c>, <c>task</c>.</summary>
    [JsonConverter(typeof(HostedModelKindJsonConverter))]
    public HostedModelKind Kind { get; set; } = HostedModelKind.Chat;

    /// <summary>
    /// For <see cref="HostedModelKind.TaskModel"/> models: the task kind (<c>speech-recognition</c>, <c>speech-synthesis</c>, <c>image-generation</c>,
    /// ... as in <c>Sharplight.Models.ModelKinds</c>). Optional for <see cref="HostedModelKind.Embedding"/> models (<c>text-embedding</c>,
    /// <c>multi-vector-embedding</c>, <c>sparse-embedding</c>; default: what the model is) and <see cref="HostedModelKind.Reranker"/> models
    /// (<c>text-reranking</c>, or <c>multi-vector-embedding</c> for a ColBERT model ranking by MaxSim; default: <c>text-reranking</c>, which
    /// also takes ColBERT models).
    /// </summary>
    public string? Task { get; set; }

    /// <summary>Further files by role (e.g. a vocoder or a VAE of a task model).</summary>
    public Dictionary<string, string>? Auxiliary { get; set; }

    /// <summary>
    /// Device features (<see cref="Runtime.DeviceFeatures"/>) this model's compilations must not use, on top of
    /// <see cref="SharplightHostingOptions.DisabledFeatures"/>, e.g. <c>block_scaled_fp8</c> to keep a checkpoint's f32 FP8 scales.
    /// </summary>
    public List<string>? DisabledFeatures { get; set; }

    /// <summary>
    /// Segment workers on other machines (<c>host:port</c>, in pipeline order) that run the later layers of a model too large for this one
    /// (multi-node pipeline parallel, docs/multinode.md): the model is split over <see cref="HostedModelTuning.Device"/> and the workers by free
    /// memory. Every worker serves its own copy of the same model. Null or empty: the model runs on this machine only.
    /// </summary>
    public IList<string>? Workers { get; set; }

    /// <summary>Free text shown in listings (default: the path).</summary>
    public string? Description { get; set; }
}
