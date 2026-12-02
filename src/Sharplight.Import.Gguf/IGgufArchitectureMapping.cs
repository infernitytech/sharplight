using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// Everything architecture-specific about importing one GGUF (llama.cpp) architecture: the canonical
/// architecture id, the hyper-parameter map and the tensor name map. llama.cpp's naming stays inside this
/// assembly; adding a model family is one class implementing this interface plus its entry in
/// <see cref="GgufArchitectureMappings"/>.
/// </summary>
internal interface IGgufArchitectureMapping
{
    /// <summary>GGUF <c>general.architecture</c> values handled (e.g. "qwen35").</summary>
    public IReadOnlyList<string> GgufArchitectures { get; }

    /// <summary>Canonical architecture id (e.g. "qwen3_5").</summary>
    public string Architecture { get; }

    /// <summary>
    /// The hyper-parameters or features of this file that the mapping (or the adapter it maps to) does not run, as one reason each; none
    /// when it accepts the file. The importer rejects a file with reasons before mapping it, and <see cref="GgufSupport.Validate"/> reports
    /// them before the file is downloaded (from its header), so a mapping names a variant it rejects here instead of throwing while it maps.
    /// Only metadata and the tensor table (<see cref="GgufMetadataView.Tensor"/>) may be read, never tensor data. Default: none.
    /// </summary>
    /// <param name="gguf">The file's metadata and tensors.</param>
    public IEnumerable<string> Validate(GgufMetadataView gguf) => [];

    /// <summary>Canonical <c>{arch}.*</c> hyper-parameters (full keys) from the GGUF metadata.</summary>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView gguf);

    /// <summary>Canonical name of a GGUF tensor, or null when it has none (the import then fails).</summary>
    public string? MapWeightName(string ggufName, GgufMetadataView gguf);

    /// <summary>
    /// The attachment a GGUF tensor is stored as instead of a weight (data a host-side component reads, e.g. a feature extractor's filter
    /// bank under <c>feature-extractor/mel-filters</c>), or null when the tensor is a weight. Default: none.
    /// </summary>
    public string? MapAttachmentName(string ggufName, GgufMetadataView gguf) => null;

    /// <summary>
    /// Optional value/layout transform of a tensor that already carries its canonical name (e.g. a lazily derived row
    /// permutation), so canonical weights are format independent. Default: unchanged (zero-copy).
    /// </summary>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView gguf) => weight;

    /// <summary>
    /// Attachments that GGUF does not store but the metadata determines (e.g. the filter bank of a feature extractor, when the file only
    /// names the filter parameters). Default: none.
    /// </summary>
    /// <param name="gguf">The file's metadata and tensors.</param>
    public IReadOnlyDictionary<string, IWeightSource> SyntheticAttachments(GgufMetadataView gguf) => new Dictionary<string, IWeightSource>();

    /// <summary>
    /// Whether a GGUF tensor is left out of the import on purpose (a part of the file the architecture does not run, e.g. a voice-activity
    /// head next to a speech recognizer, which has its own detector). Default: none.
    /// </summary>
    /// <param name="ggufName">The tensor name.</param>
    /// <param name="gguf">The file's metadata and tensors.</param>
    public bool IgnoresTensor(string ggufName, GgufMetadataView gguf) => false;

    /// <summary>Canonical weights that GGUF does not store but the metadata determines (e.g. computed rope frequency factors).</summary>
    public IEnumerable<WeightInfo> SyntheticWeights(GgufMetadataView gguf, IReadOnlyDictionary<string, WeightInfo> weights) => [];

    /// <summary>
    /// Last chance to adjust the canonical hyper-parameters once the canonical weights are known, for architectures whose layout is only
    /// visible from the tensors present (e.g. a missing MLP norm means attention and MLP run in parallel). Default: no change.
    /// </summary>
    public void RefineHyperParameters(Dictionary<string, object> hyperParameters, GgufMetadataView gguf, IReadOnlyDictionary<string, WeightInfo> weights)
    {
    }

    /// <summary>
    /// The canonical architecture id for this particular file. Mappings whose GGUF architecture covers several
    /// layouts (e.g. <c>clip</c> projector types) override it; default: <see cref="Architecture"/>.
    /// </summary>
    public string ResolveArchitecture(GgufMetadataView gguf) => Architecture;

    /// <summary>
    /// What restricts one of <see cref="GgufArchitectures"/> when it runs only in part (as <c>docs/model-support.md</c> lists it as
    /// partial), or null when it is fully supported. Default: null.
    /// </summary>
    /// <param name="ggufArchitecture">One of <see cref="GgufArchitectures"/>.</param>
    public string? PartialSupport(string ggufArchitecture) => null;

    /// <summary>
    /// The mapping for this particular file when files of different layouts share one <c>general.architecture</c> (openbmb's MiniCPM-o audio GGUF and
    /// whisper.cpp's files are both <c>whisper</c>); the importer and the header check ask it right after finding the mapping. Default: this mapping.
    /// </summary>
    /// <param name="gguf">The file's metadata and tensors.</param>
    public IGgufArchitectureMapping ForLayout(GgufMetadataView gguf) => this;

    /// <summary>The files of this architecture are multimodal projectors (mmproj), loaded next to a language model, not models of their own.</summary>
    public bool IsProjector => false;

    /// <summary>
    /// The files of this architecture are speculative-decoding drafters (EAGLE-3, Gemma 4 assistants), loaded as the draft source of their target
    /// model, not models of their own.
    /// </summary>
    public bool IsDraftModel => false;
}
