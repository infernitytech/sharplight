namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A form of a fused row norm's kernel for the batches whose pass-1 outputs another launch already stored (#1149: the residual Add of
/// <c>[Add]+RmsNorm</c>, written by the producing GEMM's store): it computes the group from <paramref name="PreStatements"/>, which read
/// the stored values, loads the inputs as <paramref name="Loads"/> says (the Add's operands not at all), and stores no pass-1 output.
/// The other batches run the plain statements with <paramref name="PlainLoads"/> (the stored input not loaded).
/// </summary>
/// <param name="PreStatements">The group's statements for the stored batches.</param>
/// <param name="Loads">Load expressions replacing inputs' loads in the stored form (unread inputs: a constant).</param>
/// <param name="PlainLoads">Load expressions replacing inputs' loads in the plain form.</param>
/// <param name="Serves">The batches the stored form serves.</param>
internal sealed record RowNormStoredForm(List<string> PreStatements, IReadOnlyDictionary<int, string> Loads, IReadOnlyDictionary<int, string> PlainLoads,
    Func<Bindings, bool> Serves);
