using Sharplight.Llm.Embeddings;
using Sharplight.Models;

namespace Sharplight.Llm.Scoring;

/// <summary>Load options of a decision model for <see cref="SpanScorer"/> (<c>TaskModel.Load</c>); <see cref="Tasks.TaskLoadOptions.MaxBatchTokens"/> bounds the prompt length.</summary>
public sealed class SpanScorerLoadOptions : PackedModelLoadOptions
{
    /// <summary>Most questions per prompt.</summary>
    public int MaxQuestions { get; set; } = 64;

    /// <summary>Most options per prompt (all questions together).</summary>
    public int MaxOptions { get; set; } = 512;

    /// <summary>The adapter options of a decision model: only the context length, KV cache and recurrent state types of the load, none of <see cref="Tasks.TaskLoadOptions.Adapter"/>'s other settings.</summary>
    internal override AdapterOptions LoadAdapter(int? contextLength = null)
    {
        var load = base.LoadAdapter(contextLength);
        return new AdapterOptions().ForLoad(load.KvCacheType, load.RequireKvCacheType, load.ContextLength, load.RecurrentStateType);
    }
}
