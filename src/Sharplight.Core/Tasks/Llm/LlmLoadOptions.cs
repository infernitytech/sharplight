using Sharplight.Models;
using Sharplight.Tasks;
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
    /// Slots: sequences the model decodes together (of a serving batch decoder, <see cref="Serving.Hosting.ChatModelOptions.Slots"/>; default 1). The automatic rows per forward pass
    /// (<see cref="LlmModel.BatchTokens"/>) are bounded by the context of all of them rather than of one: a serving step carries the
    /// prompt chunks of several sequences, so a short per-sequence context does not shrink the steps that prefill a wave of prompts.
    /// </summary>
    public int Slots { get; set; } = 1;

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
}
