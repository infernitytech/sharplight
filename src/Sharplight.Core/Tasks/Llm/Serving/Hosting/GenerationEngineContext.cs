using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>What an <see cref="IGenerationEngineFactory"/> builds an engine from: the loaded model, its serving options and the memory it may take.</summary>
public sealed class GenerationEngineContext
{
    /// <summary>The loaded language model (the engine does not own it).</summary>
    public required LlmModel Model { get; init; }

    /// <summary>The serving options (<see cref="ChatModelOptions.Service"/> is the chat layer's, not the engine's).</summary>
    public required ChatModelOptions Options { get; init; }

    /// <summary>Context length per request (the load option's).</summary>
    public required int ContextLength { get; init; }

    /// <summary>The placement's devices in pipeline order.</summary>
    public IReadOnlyList<DeviceInfo> Devices { get; init; } = [];

    /// <summary>
    /// Device bytes the whole engine (decoders, activations, draft heads, media towers) may take on the primary device, or null for the devices
    /// as configured. The model host sets it when it loads the model into less memory than its footprint.
    /// </summary>
    public long? MemoryLimit { get; init; }

    /// <summary>Receives load decisions worth a log line, or null.</summary>
    public Action<string>? Log { get; init; }
}
