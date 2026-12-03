using System.Text.Json.Serialization;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// What a model registered on a <see cref="ModelHost"/> does, which selects its loader and the endpoints that serve it (not to be confused with the
/// task kind strings of <c>Sharplight.Models.ModelKinds</c>, which a <see cref="TaskModel"/> model names in addition). Chat models serve the
/// completion APIs; the others are reserved for model types that other components register.
/// </summary>
public enum HostedModelKind
{
    /// <summary>A generative chat / completion model.</summary>
    Chat,

    /// <summary>A text embedding model.</summary>
    Embedding,

    /// <summary>A reranking (cross-encoder) model.</summary>
    Reranker,

    /// <summary>
    /// A model of the task layer (speech recognition, speech synthesis, image generation, ...) whose client comes from the <c>TaskClientProvider</c>;
    /// its task kind string says which. JSON: <c>"task"</c>.
    /// </summary>
    [JsonStringEnumMemberName("task")]
    TaskModel,
}
