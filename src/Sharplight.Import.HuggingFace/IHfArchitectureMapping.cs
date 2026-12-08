using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Everything architecture-specific about importing one Hugging Face <c>model_type</c>: the canonical architecture id,
/// the hyper-parameter map and the weight name map including value/layout transforms. Adding a model family
/// is one class implementing this interface plus its entry in <see cref="HfArchitectureMappings"/>.
/// </summary>
internal interface IHfArchitectureMapping
{
    /// <summary>Canonical architecture id (e.g. "qwen3_5").</summary>
    public string Architecture { get; }

    /// <summary>HF <c>model_type</c> values handled.</summary>
    public IReadOnlyList<string> ModelTypes { get; }

    /// <summary>
    /// The hyper-parameters or features of this checkpoint that the mapping (or the adapter it maps to) does not run, as one reason each;
    /// none when it accepts the checkpoint. The importer rejects a checkpoint with reasons before mapping it, and
    /// <see cref="HfSupport.Validate"/> reports them from <c>config.json</c> before the checkpoint is downloaded, so a mapping names a
    /// variant it rejects here instead of throwing while it maps. Only the configuration may be read. Default: none.
    /// </summary>
    /// <param name="config">The checkpoint's configuration.</param>
    public IEnumerable<string> Validate(HfConfig config) => [];

    /// <summary>Canonical <c>{arch}.*</c> hyper-parameters (full keys, including the architecture prefix).</summary>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig config, HuggingFaceImportOptions options);

    /// <summary>
    /// Canonical weights. Unchanged tensors must be zero-copy views (<see cref="SafetensorsTensor.ToWeightInfo"/> + <c>As</c>);
    /// transformed ones lazy (<see cref="WeightInfo.Derived"/>). Tensors that belong to other models/sources
    /// (vision tower, ...) are skipped; tensors that are neither mapped nor skipped must throw.
    /// </summary>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options);

    /// <summary>
    /// What restricts one of <see cref="ModelTypes"/> when it runs only in part (as <c>docs/model-support.md</c> lists it as partial),
    /// or null when it is fully supported. Default: null.
    /// </summary>
    /// <param name="modelType">One of <see cref="ModelTypes"/>.</param>
    public string? PartialSupport(string modelType) => null;

    /// <summary>
    /// Checkpoints of this mapping are speculative-decoding drafters (EAGLE-3, Gemma 4 assistants), loaded as the draft source of their target
    /// model, not models of their own. Default: false.
    /// </summary>
    public bool IsDraftModel => false;

    /// <summary>
    /// Checkpoint files beside the shards whose tensors <see cref="MapWeights"/> also receives, each with the prefix its tensor names get there
    /// (OpenVLA-OFT's action head and proprio projector, PyTorch files next to the safetensors shards). Default: none.
    /// </summary>
    /// <param name="config">The checkpoint's <c>config.json</c>.</param>
    /// <param name="directory">The checkpoint directory.</param>
    public IReadOnlyList<(string Path, string Prefix)> SideCheckpoints(HfConfig config, string directory) => [];

    /// <summary>
    /// Canonical attachments of the checkpoint (<see cref="ModelSource.Attachments"/>: a feature extractor's filter bank, ...), by canonical
    /// attachment name. Default: none.
    /// </summary>
    /// <param name="config">The checkpoint's <c>config.json</c>.</param>
    /// <param name="directory">The checkpoint directory.</param>
    public IReadOnlyDictionary<string, IWeightSource> MapAttachments(HfConfig config, string directory) => new Dictionary<string, IWeightSource>();

    /// <summary>
    /// Whether the checkpoint has a tokenizer the importer translates into the canonical tokenizer keys. False for models without text
    /// (image encoders, detectors, ...). Default: true.
    /// </summary>
    public bool NeedsTokenizer => true;

    /// <summary>
    /// Adds canonical metadata that needs more than <c>config.json</c> (companion files of the checkpoint, the translated tokenizer in
    /// <paramref name="metadata"/>). Called after the hyper-parameters and the tokenizer keys are in place. Default: nothing.
    /// </summary>
    /// <param name="metadata">The canonical metadata being built.</param>
    /// <param name="config">The checkpoint's <c>config.json</c>.</param>
    /// <param name="directory">The checkpoint directory.</param>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
    }

    /// <summary>
    /// The companion folders of the checkpoint by auxiliary role (a TTS model's codec in a subfolder), which <see cref="HuggingFaceImporter.FindCompanions"/> reports
    /// for the loader to open. Default: none.
    /// </summary>
    /// <param name="directory">The checkpoint directory.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string directory) => new Dictionary<string, string>();

    /// <summary>
    /// The separate models that belong to the checkpoint by role (<see cref="HuggingFaceImporter.FindPairedModels"/>: Qwen2.5-Omni's talker and token2wav, its own
    /// voice). Default: none.
    /// </summary>
    /// <param name="directory">The checkpoint directory.</param>
    public IReadOnlyDictionary<string, string> FindPairedModels(string directory) => new Dictionary<string, string>();
}
