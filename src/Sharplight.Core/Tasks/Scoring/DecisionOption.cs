using System.Text.Json.Nodes;

namespace Sharplight.Scoring;

/// <summary>An option of a <see cref="DecisionQuestion"/>: its key (the answer) and its description (text, a JSON object or array, or none).</summary>
/// <param name="Key">The key of the option, returned as the answer.</param>
/// <param name="Description">Its description, or <see langword="null"/>; a value that is not a string is given to the model as JSON text.</param>
public sealed record DecisionOption(string Key, JsonNode? Description = null);
