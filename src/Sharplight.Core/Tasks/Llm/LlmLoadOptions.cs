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
    /// Slots: sequences the model decodes together (the concurrent requests of a serving engine, <see cref="Serving.Hosting.ChatModelOptions.MaxConcurrentRequests"/> or the batching engine's slots; default 1). The automatic rows per forward pass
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

    /// <summary>
    /// Batch-invariant serving (default false; #1453): a serving step chooses its attention form per sequence instead of per step, so a
    /// sequence's logits stop depending on how many and which other requests share the step. Causal attention takes its kernel per run:
    /// runs shorter than 16 rows (decode rows, short prompt chunks) split-K decoding, whose key ranges follow each row's own keys (not the
    /// step's rows), longer runs flash attention; the decoder no longer pads a short prompt chunk into a long one. CUDA, where the hand-written
    /// attention kernels serve the model; other providers keep the per-step choice. Cost (Qwen3-8B-FP8, RTX 5090, docs/benchmarks/1453.md):
    /// decode steps of 16-64 rows within ±1 %, 1-4 rows +1.5-8 % at 2,048-4,096 keys (fewer key ranges: the partials of every row of a
    /// step share a fixed scratch), prompt-only steps unchanged, steps mixing decode rows with prompt chunks +2-3 %. Dense matmuls of 16-bit,
    /// Q8_0 and K-quant weights (output heads included) take one GEMM form with one K split at every row count (#1471): about +0.25 ms per
    /// Qwen3-8B-FP4 step (its Q8_0 head); a whole bf16 model pays more (Qwen3.5-0.8B decode +23 % at 1 row, +3-8 % at 16-64, 2,048-row prompt
    /// steps +70 %; docs/benchmarks/1471.md). Block-scaled FP8 products take the hand-written FP8 GEMM from one row in the forms that sum K
    /// alike, without the block-scaled MMA (#1472): Qwen3-8B-FP8 decode +85 % at 1 row, +28 % at 16, +7 % at 64, prompt steps +36-46 %
    /// (docs/benchmarks/1472.md). Dense NVFP4 is row-invariant since #1110. The serving engine keeps every prompt run at least 16 rows long
    /// unless the whole prompt is shorter (#1473): it never cuts a prompt into a shorter chunk under the step budget, and a prompt that a
    /// slot's context or the prefix cache holds recomputes its last 16 rows or more and reuses only rows computed in the attention form it
    /// computes them in alone (not a longer prompt's rows for a short prompt, not an earlier answer's decoded rows for the next chat turn's
    /// prompt), so prompt rows take the same attention arithmetic as when the prompt runs alone (docs/benchmarks/1473.md). <c>SHARPLIGHT_BATCH_INVARIANT=0|1</c> overrides it for measurements.
    /// </summary>
    public bool BatchInvariant { get; set; }
}
