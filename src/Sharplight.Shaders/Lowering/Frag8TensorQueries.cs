namespace Sharplight.Shaders.Lowering;

/// <summary>Where the score product of <c>fm</c>'s tensor form reads its queries (attention.slang <c>FM_TQD</c>).</summary>
internal enum Frag8TensorQueries
{
    /// <summary>Staged as f16 (times SCALE) in threadgroup memory.</summary>
    Staged = 0,

    /// <summary>Read as f32 from the query tensor in device memory (SCALE applied to the scores).</summary>
    DeviceF32 = 1,

    /// <summary>
    /// Copied as f16 (times SCALE) into a device scratch by each workgroup at its start and read back from there (#910; padded head sizes above
    /// 256, where 32 staged query rows leave no room for a K / V tile).
    /// </summary>
    DeviceF16 = 2,
}
