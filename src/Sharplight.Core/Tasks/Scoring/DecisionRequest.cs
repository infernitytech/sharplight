using System.Text.Json.Nodes;

namespace Sharplight.Scoring;

/// <summary>
/// Typed questions about a state for a decision model (llama.cpp's <c>/v1/systemone</c> request), answered by
/// <see cref="SpanScorerDecisions.DecideAsync"/>.
/// </summary>
/// <param name="State">The content to evaluate: text, or a JSON object or array (given to the model as JSON text with sorted keys).</param>
/// <param name="Questions">The questions, in request order (ids unique).</param>
public sealed record DecisionRequest(JsonNode? State, IReadOnlyList<DecisionQuestion> Questions);
