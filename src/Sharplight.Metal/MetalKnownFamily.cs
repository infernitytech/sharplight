namespace Sharplight.Metal;

/// <summary>An Apple GPU family (<c>MTLGPUFamilyApple*</c>) the Metal provider can build profiles for without having one.</summary>
/// <param name="Id">Short identifier (<c>apple7</c>), the form <c>--profile metal:&lt;id&gt;</c> takes.</param>
/// <param name="Generation">The family generation (<c>MTLGPUFamilyApple7</c> = 7), what a live device reports as <c>apple_family</c>.</param>
/// <param name="Chips">The Apple-silicon Mac chips of the family, for listings.</param>
internal sealed record MetalKnownFamily(string Id, int Generation, string Chips);
