using Sharplight.Llm.Embeddings;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// The encoding of a passage or a question by a search model: a dense embedding (<see cref="IndexVectors.Dense"/>), a sparse vector
/// (<see cref="IndexVectors.Sparse"/>) or token vectors (<see cref="IndexVectors.MultiVector"/>); the other members are empty.
/// </summary>
/// <param name="Dense">The normalized embedding, or empty.</param>
/// <param name="Sparse">The vocabulary weights, or null.</param>
/// <param name="Tokens">The token vectors, or null.</param>
internal sealed record SearchVector(float[] Dense, SparseVector? Sparse = null, MultiVectorEmbedding? Tokens = null);
