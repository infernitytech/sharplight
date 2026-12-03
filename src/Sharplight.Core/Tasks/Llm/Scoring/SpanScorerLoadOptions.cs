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

    /// <summary>The adapter options of a decision model: only the KV cache type and context length of <see cref="Tasks.TaskLoadOptions.Adapter"/>.</summary>
    internal override AdapterOptions LoadAdapter() => new() { KvCacheType = Adapter.KvCacheType, ContextLength = Adapter.ContextLength };
}
