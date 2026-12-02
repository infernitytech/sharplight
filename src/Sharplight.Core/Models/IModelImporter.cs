namespace Sharplight.Models;

/// <summary>
/// Reads a model container format (GGUF, Hugging Face safetensors checkpoints, ONNX, ...) and
/// translates it into the canonical <see cref="ModelSource"/> description defined by
/// <see cref="CanonicalKeys"/>. Importers live in their own assemblies and only reference Core;
/// nothing else in Sharplight depends on a particular importer.
/// </summary>
/// <remarks>
/// The canonical description fixes: architecture ids, hyper-parameter keys, tokenizer keys,
/// weight names and weight <em>semantics</em> (layout, sign conventions, folded constants).
/// An importer is responsible for every translation needed to reach it, typically with
/// lazily-derived weights (<see cref="WeightInfo.Derived"/>).
/// </remarks>
public interface IModelImporter
{
    /// <summary>Short format id, e.g. "gguf", "hf".</summary>
    public string Format { get; }

    /// <summary>Cheap check (extension, magic bytes, directory layout) whether this importer handles <paramref name="path"/>.</summary>
    public bool CanOpen(string path);

    /// <summary>
    /// Rank among importers that accept the same path (<see cref="ModelImporterCatalog.TryFind"/> asks the highest first). Generic
    /// container importers keep the default 0; an importer for one kind of content inside a shared container (e.g. diffusion
    /// checkpoints stored as GGUF or safetensors) returns a higher value and checks the content in <see cref="CanOpen"/>.
    /// </summary>
    public int Priority => 0;

    /// <summary>Opens <paramref name="path"/> (a file or a directory) as a canonical model source.</summary>
    public ModelSource Open(string path);

    /// <summary>
    /// Opens the start of a model file (e.g. the part of a download that is there) far enough to size the model: names, types and shapes of
    /// every weight; reading data that is not there fails. Formats without such a start (the default) open the whole model.
    /// </summary>
    /// <param name="path">A file or a directory, possibly incomplete.</param>
    public ModelSource OpenHeader(string path) => Open(path);

    /// <summary>
    /// The companion files the model at <paramref name="path"/> needs and this importer finds next to it, by auxiliary role (e.g. the
    /// text encoders and the VAE of a transformer-only diffusion checkpoint). <see cref="M:Sharplight.Models.ModelImporterCatalog.OpenSet(System.String,System.Collections.Generic.IEnumerable{System.Collections.Generic.KeyValuePair{System.String,System.String}})"/> opens them for
    /// the roles the caller does not give; empty by default.
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string path) => new Dictionary<string, string>();

    /// <summary>
    /// The companion files the model at <paramref name="path"/> needs, in presentation order (e.g. the CLIP and T5 text encoders and the
    /// VAE of a transformer-only diffusion checkpoint); empty when it needs none (the default).
    /// </summary>
    /// <param name="path">The primary model file or directory.</param>
    public IReadOnlyList<CompanionFile> DescribeCompanions(string path) => [];

    /// <summary>
    /// Whether this importer can load a multi-component pipeline repository (a Diffusers <c>model_index.json</c>), judged from its pipeline
    /// class and component names before anything is downloaded. Null (the default) when the importer does not know the pipeline kind.
    /// </summary>
    /// <param name="pipelineClass">The pipeline class the repository declares.</param>
    /// <param name="components">The component folder names it uses.</param>
    public PipelineSupport? ClassifyPipeline(string pipelineClass, IReadOnlyCollection<string> components) => null;
}
