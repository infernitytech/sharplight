using System.Text.Json.Nodes;
using Sharplight.Vision;

namespace Sharplight.Scoring;

/// <summary>
/// Typed questions about a state for a decision model (llama.cpp's <c>/v1/systemone</c> request), answered by
/// <see cref="SpanScorerDecisions.DecideAsync"/>.
/// </summary>
/// <param name="State">The content to evaluate: text, or a JSON object or array (given to the model as JSON text with sorted keys).</param>
/// <param name="Questions">The questions, in request order (ids unique).</param>
/// <param name="Images">
/// Images the state comes with (at most <see cref="DecisionPrompts.MaxImages"/>), or <see langword="null"/> for none: Clef reads them before the state text
/// (<see cref="ISpanScorer.SupportsImages"/>); Decision 2.0 takes none.
/// </param>
public sealed record DecisionRequest(JsonNode? State, IReadOnlyList<DecisionQuestion> Questions, IReadOnlyList<RgbImage>? Images = null);
