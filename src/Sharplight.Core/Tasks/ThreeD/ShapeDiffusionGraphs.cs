namespace Sharplight.ThreeD;

/// <summary>
/// Graph, input, output and configuration names of latent shape diffusion models (Hunyuan3D 2.x): an image encoder, a flow-matching denoiser over the
/// shape autoencoder's latent tokens, the autoencoder's decoder, and a point graph that evaluates the decoded shape's field at 3-D points. The model kind is
/// <see cref="Models.ModelKinds.ThreeDGeneration"/>.
/// </summary>
public static class ShapeDiffusionGraphs
{
    /// <summary>The image graph: input <see cref="PatchesInput"/>, output <see cref="Context"/>.</summary>
    public const string Condition = "shape_condition";

    /// <summary>
    /// The denoiser: inputs <see cref="Latent"/>, <see cref="Timestep"/>, <see cref="Context"/> and, guidance-distilled, <see cref="Guidance"/>;
    /// output <see cref="Velocity"/> (from noise at σ = 0 to data at σ = 1).
    /// </summary>
    public const string Denoise = "shape_denoise";

    /// <summary>
    /// The shape decoder: input <see cref="Latent"/> in model space (the graph undoes the latent scaling); outputs <see cref="Keys"/> and <see cref="Values"/>,
    /// what the point graph's cross-attention reads.
    /// </summary>
    public const string Decode = "shape_decode";

    /// <summary>The point graph: inputs <see cref="Points"/>, <see cref="Keys"/> and <see cref="Values"/>; output <see cref="Field"/>.</summary>
    public const string Query = "shape_query";

    /// <summary>Image patches [patches, 3·patch²] (channel, row, column per patch), normalized.</summary>
    public const string PatchesInput = "patches";

    /// <summary>The image tokens [C, D], the class token first (multi-view models: [views · C, D], each view's tokens with its view embedding added).</summary>
    public const string Context = "context";

    /// <summary>The latent tokens [N, channels].</summary>
    public const string Latent = "latent";

    /// <summary>The flow time σ · 1000 [1].</summary>
    public const string Timestep = "timestep";

    /// <summary>The guidance scale · 1000 [1] (guidance-distilled models).</summary>
    public const string Guidance = "guidance";

    /// <summary>The predicted velocity [N, channels].</summary>
    public const string Velocity = "velocity";

    /// <summary>The point cross-attention's keys [N, heads, head dim].</summary>
    public const string Keys = "keys";

    /// <summary>The point cross-attention's values [N, heads, head dim].</summary>
    public const string Values = "values";

    /// <summary>Points [P, 3] in the model's cube.</summary>
    public const string Points = "points";

    /// <summary>The field [P, 1] at the points: positive inside the object, the surface at 0.</summary>
    public const string Field = "field";

    /// <summary>Feature-extractor config key: the network's input side in pixels.</summary>
    public const string ImageSizeKey = "imageSize";

    /// <summary>Feature-extractor config key: the side of the prepared (framed) image.</summary>
    public const string PreparedSizeKey = "preparedSize";

    /// <summary>Feature-extractor config key: the patch size.</summary>
    public const string PatchSizeKey = "patchSize";

    /// <summary>
    /// Feature-extractor config key: the most views the model takes (1, or 4 for Hunyuan3D-2mv: front, left, back, right; see <see cref="ObjectSide"/>).
    /// </summary>
    public const string ViewCountKey = "viewCount";

    /// <summary>
    /// Adapter dimension: the views whose image tokens the denoiser's <see cref="Context"/> holds, one view's tokens after another (default 1; up to
    /// <see cref="ViewCountKey"/>).
    /// </summary>
    public const string ViewsDimension = "views";

    /// <summary>Feature-extractor config key: the object's share of the framed image.</summary>
    public const string ForegroundRatioKey = "foregroundRatio";

    /// <summary>Scheduler config key: the schedule (<see cref="EulerSchedule"/> or <see cref="ConsistencySchedule"/>).</summary>
    public const string ScheduleKey = "schedule";

    /// <summary>Scheduler config key: training timesteps.</summary>
    public const string TrainStepsKey = "trainSteps";

    /// <summary>Scheduler config key: the static shift of <see cref="EulerSchedule"/>.</summary>
    public const string ShiftKey = "shift";

    /// <summary>Scheduler config key: the distilled timesteps of <see cref="ConsistencySchedule"/>.</summary>
    public const string ConsistencyStepsKey = "consistencySteps";

    /// <summary>Scheduler config key: the default number of steps.</summary>
    public const string StepsKey = "steps";

    /// <summary>Scheduler config key: the default guidance scale.</summary>
    public const string GuidanceScaleKey = "guidanceScale";

    /// <summary>Decoder config key: the half side of the cube the field is sampled on.</summary>
    public const string BoundsKey = "bounds";

    /// <summary>Decoder config key: the default cells per side of the grid.</summary>
    public const string ResolutionKey = "resolution";

    /// <summary>The flow-matching Euler schedule.</summary>
    public const string EulerSchedule = "flow_match_euler";

    /// <summary>The consistency-distilled flow-matching schedule (few-step models).</summary>
    public const string ConsistencySchedule = "consistency_flow_match_euler";
}
