using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Llm;

/// <summary>
/// Options for loading and compiling a language model with <see cref="TaskModel.Load(ModelLoader, TaskLoadOptions, CancellationToken)"/> (viewed as an <see cref="LlmModel"/>): the
/// settings every model kind shares (<see cref="TaskLoadOptions"/>; <see cref="TaskLoadOptions.ContextLength"/> defaults to 8192 here
/// and <see cref="TaskLoadOptions.MaxBatchTokens"/> to 0, the automatic choice of <see cref="LlmModel.BatchTokens"/>) plus the
/// text-generation ones. Settable properties, so it binds with Microsoft.Extensions.Options.
/// </summary>
public sealed class LlmLoadOptions : TaskLoadOptions
{
    /// <summary>Creates options with the text-generation defaults (8192-token context, automatic rows per forward pass).</summary>
    public LlmLoadOptions()
    {
        ContextLength = 8192;
        MaxBatchTokens = 0;
    }

    /// <summary>
    /// Element type of the attention KV caches, overriding <see cref="AdapterOptions.KvCacheType"/> of <see cref="TaskLoadOptions.Adapter"/>: f16,
    /// f32, or the block-quantized q8_0 (about half the memory of f16) / q4_0 (about a quarter). Caches whose rows per head are not
    /// whole 32-value blocks stay f16. Null keeps the adapter setting (default f16). A package (<c>.slm</c>) keeps the type it was built with when
    /// this is null; another type is honoured by rebuilding its graphs from the stored weights and metadata, and the load fails when the package
    /// cannot be rebuilt (see <see cref="PackageGraphs"/>; f16 keeps a package's smaller caches unless <see cref="AdapterOptions.PackageGraphs"/>
    /// is <see cref="PackageGraphs.Rebuild"/>).
    /// </summary>
    public DataType? KvCacheType { get; set; }

    /// <summary>
    /// Slots: sequences the model decodes together (of a serving batch decoder, <see cref="Serving.Hosting.ChatModelOptions.Slots"/>; default 1). The automatic rows per forward pass
    /// (<see cref="LlmModel.BatchTokens"/>) are bounded by the context of all of them rather than of one: a serving step carries the
    /// prompt chunks of several sequences, so a short per-sequence context does not shrink the steps that prefill a wave of prompts.
    /// </summary>
    public int Slots { get; set; } = 1;

    /// <summary>
    /// Element type of 16-bit-capable recurrent states (the state matrices of the gated delta rule, the selective scan and the RWKV
    /// recurrences), overriding
    /// <see cref="AdapterOptions.RecurrentStateType"/> of <see cref="TaskLoadOptions.Adapter"/>: f32, bf16 or f16. Null: bf16 when
    /// <see cref="TaskLoadOptions.AllowReducedPrecision"/> is set, otherwise the adapter setting (default f32). The environment variable
    /// <c>SHARPLIGHT_RECURRENT_STATE</c> (f32, bf16, f16) overrides both. A package keeps the type it was built with unless its graphs are rebuilt
    /// (<see cref="AdapterOptions.PackageGraphs"/> = <see cref="PackageGraphs.Rebuild"/> uses the recorded type; <c>sharplight-convert rebuild</c>).
    /// </summary>
    public DataType? RecurrentStateType { get; set; }

    /// <summary>
    /// Image token budget (output tokens per image): the vision encoder is compiled for at most
    /// <c>MaxTokens</c> tokens per image and images are resized to fit (default: the model's own pixel budget, at most 1024 tokens);
    /// <c>MinTokens</c> upsizes small images.
    /// </summary>
    public ImageTokenLimits? ImageTokens { get; set; }

    /// <summary>
    /// Choose tokens on the accelerator that computes the logits (default true): greedy and temperature / top-k / top-p / min-p sampling
    /// then download only token ids instead of the full logits. Sampling features the device path cannot express (repetition
    /// penalties, logit bias, alternatives for logprobs) still run on the CPU. Also disabled by <c>SHARPLIGHT_DEVICE_SAMPLING=0</c>.
    /// </summary>
    public bool DeviceSampling { get; set; } = true;

    /// <summary>
    /// The adapter options a load builds the model with: <see cref="TaskLoadOptions.Adapter"/> with <see cref="KvCacheType"/>,
    /// <see cref="TaskLoadOptions.ContextLength"/> (when the adapter sets none) and the resolved <see cref="RecurrentStateType"/>.
    /// </summary>
    internal override AdapterOptions LoadAdapter()
    {
        var adapter = Adapter.With(KvCacheType ?? Adapter.KvCacheType, Adapter.ContextLength > 0 ? Adapter.ContextLength : ContextLength,
            DiagnosticSwitches.RecurrentState ?? RecurrentStateType ?? (AllowReducedPrecision ? DataType.BF16 : Adapter.RecurrentStateType));
        adapter.RequireKvCacheType |= KvCacheType is not null;
        return adapter;
    }
}
