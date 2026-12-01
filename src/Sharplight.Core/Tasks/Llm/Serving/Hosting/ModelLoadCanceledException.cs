namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// The model's load was cancelled (<see cref="ModelHost.CancelLoad"/>, an unload while it loaded, or the host's disposal) before it finished;
/// the model is unloaded again and a later request loads it anew.
/// </summary>
public sealed class ModelLoadCanceledException(string name)
    : ModelHostException($"Loading the model '{name}' was cancelled.", "model_load_canceled");
