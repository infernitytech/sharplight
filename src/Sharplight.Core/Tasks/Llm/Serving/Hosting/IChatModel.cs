using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// A loaded model (<see cref="LoadedModel"/>) that serves chat / completion requests: what a lease on a <see cref="HostedModelKind.Chat"/> model
/// holds (<c>lease.As&lt;IChatModel&gt;()</c>).
/// </summary>
public interface IChatModel
{
    /// <summary>The loaded language model, or null when the instance does not own one (a service adopted with <see cref="ModelHost.Adopt(string, ModelService, string?)"/>).</summary>
    public LlmModel? Model { get; }
    /// <summary>The scheduler serving the model.</summary>
    public InferenceEngine Engine { get; }
    /// <summary>The chat layer over <see cref="Engine"/>.</summary>
    public ModelService Service { get; }
}
