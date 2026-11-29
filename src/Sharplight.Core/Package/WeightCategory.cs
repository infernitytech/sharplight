namespace Sharplight.Package;

/// <summary>llama.cpp's tensor categories (<c>tensor_get_category</c>), read from canonical weight names.</summary>
internal enum WeightCategory
{
    Other,
    TokenEmbedding,
    Output,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionQkv,
    AttentionOutput,
    FfnUp,
    FfnGate,
    FfnDown,
}
