using Sharplight.Llm;
using Sharplight.Runtime;

namespace Sharplight.Cli;

/// <summary>
/// A loaded model together with the devices it runs on; disposing releases both in dependency order. Generation compiles a serving engine
/// (<see cref="LlmModel.CreateEngine(Llm.Serving.Hosting.ChatModelOptions)"/>); <c>--bench</c>, <c>--logits</c> and <c>--trace</c> compile a
/// single-sequence session of <see cref="Graph"/> in Sharplight.Cli.Diagnostics.
/// </summary>
internal sealed class LoadedModel : IDisposable
{
    private readonly IReadOnlyList<DeviceSlot> _devices;
    private readonly DeviceSlot? _fallback;

    public LoadedModel(LlmModel model, string graph, IReadOnlyList<DeviceSlot> devices, DeviceSlot? fallback)
    {
        Model = model;
        Graph = graph;
        _devices = devices;
        _fallback = fallback;
    }

    public LlmModel Model { get; }

    /// <summary>The pipeline device slots (local devices, then segment workers).</summary>
    public IReadOnlyList<DeviceSlot> Devices => _devices;

    /// <summary>The CPU fallback slot (<c>--cpu-offload</c>), if any.</summary>
    public DeviceSlot? Fallback => _fallback;

    /// <summary>The decode graph the step-by-step tools compile (the multimodal one when the command line has images).</summary>
    public string Graph { get; }

    /// <summary>Every device the model runs on: the pipeline slots, then the CPU fallback.</summary>
    public IReadOnlyList<DeviceInfo> DeviceInfos => [.. (_fallback is { } fallback ? [.. _devices, fallback] : _devices).Select(slot => slot.Device.Info)];

    public void Dispose()
    {
        Model.Dispose();
        foreach (var slot in _devices)
        {
            slot.Device.Dispose();
        }

        _fallback?.Device.Dispose();
    }
}
