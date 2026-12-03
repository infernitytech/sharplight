using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>A stored weight type of a model and the number of weights stored in it (<see cref="ModelInspection.WeightTypes"/>).</summary>
/// <param name="Name">The type as the format names it (e.g. <c>Q4_K</c>), or a description of an id this version does not know.</param>
/// <param name="Type">The engine's data type, or null when this version does not know the stored type.</param>
/// <param name="Count">Weights stored in this type.</param>
public sealed record WeightTypeCount(string Name, DataType? Type, int Count);
