namespace Sharplight.ThreeD;

/// <summary>
/// Graph, input, output and configuration names of triplane image-to-3D models (TripoSR): an image graph that turns the image's patches into three
/// feature planes, a density graph that evaluates the NeRF decoder on a whole marching-cubes grid, and a point graph that evaluates it on given triplane
/// features (vertex colours). The model kind is <see cref="Models.ModelKinds.ThreeDGeneration"/>.
/// </summary>
internal static class TriplaneGraphs
{
    /// <summary>The image graph: input <see cref="PatchesInput"/>, output <see cref="TriplanesOutput"/>.</summary>
    public const string Triplane = "triplane";

    /// <summary>
    /// The density graph over <c>S</c> slices of an <c>R³</c> grid (<see cref="ResolutionDimension"/>): inputs <see cref="XyInput"/> and <see cref="XzInput"/>
    /// [S, R, C] (the xy and xz planes' features sampled at the slices' grid points), <see cref="YzInput"/> [R, R, C]; output <see cref="DensityOutput"/>
    /// [S·R·R, 1], the decoder's raw density (before its bias and exponential), point (s, j, k) at row (s·R + j)·R + k.
    /// </summary>
    public const string Density = "triplane_density";

    /// <summary>The point graph: input <see cref="FeaturesInput"/> [P, 3·C] (the three planes' features per point), output <see cref="DecoderOutput"/> [P, 4].</summary>
    public const string Points = "triplane_points";

    /// <summary>Image patches [patches, 3·patch²] (channel, row, column per patch), normalized.</summary>
    public const string PatchesInput = "patches";

    /// <summary>The triplanes [3, C, H, W] (planes xy, xz, yz; a plane's first image axis is the second coordinate of its pair).</summary>
    public const string TriplanesOutput = "triplanes";

    /// <summary>Density graph input: the xy plane sampled at (x of slice s, y = j).</summary>
    public const string XyInput = "xy";

    /// <summary>Density graph input: the xz plane sampled at (x of slice s, z = k).</summary>
    public const string XzInput = "xz";

    /// <summary>Density graph input: the yz plane sampled at (y = j, z = k).</summary>
    public const string YzInput = "yz";

    /// <summary>Density graph output.</summary>
    public const string DensityOutput = "density";

    /// <summary>Point graph input.</summary>
    public const string FeaturesInput = "features";

    /// <summary>Point graph output: raw density and three raw colour channels per point.</summary>
    public const string DecoderOutput = "nerf";

    /// <summary>The adapter dimension (<see cref="Models.AdapterOptions.Dimensions"/>) giving the density graph's grid resolution.</summary>
    public const string ResolutionDimension = "resolution";

    /// <summary>Configuration key (feature extractor): the square input side in pixels.</summary>
    public const string ImageSizeKey = "imageSize";

    /// <summary>Configuration key (feature extractor): the patch side in pixels.</summary>
    public const string PatchSizeKey = "patchSize";

    /// <summary>Configuration key (feature extractor): the default foreground ratio of the prepared image.</summary>
    public const string ForegroundRatioKey = "foregroundRatio";

    /// <summary>Configuration key (decoder): half the side of the cube the object lives in.</summary>
    public const string RadiusKey = "radius";

    /// <summary>Configuration key (decoder): added to the raw density before the exponential.</summary>
    public const string DensityBiasKey = "densityBias";

    /// <summary>Configuration key (decoder): the density of the extracted surface.</summary>
    public const string ThresholdKey = "threshold";

    /// <summary>Configuration key (decoder): the grid resolution the stored density graph was built for.</summary>
    public const string ResolutionKey = "resolution";
}
