namespace Sharplight.Scoring;

/// <summary>
/// The prompt format of a decision model: how <see cref="DecisionPrompts"/> turns typed questions (<see cref="DecisionRequest"/>) into the
/// <see cref="PromptSegment"/>s of <see cref="ISpanScorer.ScoreAsync"/>. Each follows the model's reference encoder (and the "systemone" template
/// llama.cpp writes for it).
/// </summary>
public enum DecisionPromptFormat
{
    /// <summary>
    /// Cloudflare Clef (span head <c>joint_schema</c>): all questions of a request in one ChatML prompt (STATE, SCHEMA FIELDS), decided jointly;
    /// the options of a choice sorted by key, yes/no as [true, false].
    /// </summary>
    Clef,

    /// <summary>
    /// vllm-sr Decision 2.0 (span head <c>endpoint</c>): one prompt per question (Context, Task type, Question, the options, then the question
    /// span); options in request order, yes/no as [false, true] unless the criteria describe "true" first.
    /// </summary>
    VllmDecision2,
}
