using Sharplight.Runtime;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Whether padding a prompt-bearing step to a shape bucket pays on this device (<see cref="EngineOptions.PricedStepShapes"/>): the pad rows
/// cost their rows' price, measured on the steps the engine runs (a linear fit of a step's time over the rows it ran, pad rows included,
/// the recording of a new shape taken out), and save at most the recording of a new step shape, as the device reports it
/// (<see cref="SegmentRunTimings.RecordMs"/> of the steps that recorded their shape). A device whose rows are cheap next to a recording
/// (CUDA and Vulkan GEMMs that run whole 64-row token tiles; benchmarks.md §114) pads; one whose rows are expensive (a slow GPU that
/// prefills tens of tokens per second, where 60 pad rows cost about a second) does not. Until both prices were measured nothing is
/// padded. Nothing here knows a provider or a model. Not thread-safe (the scheduler thread owns it).
/// </summary>
/// <remarks>Batching engine (<see cref="InferenceEngine"/>): moves to Sharplight Server with it (open-core split, #1946); the open sequential engine does not use it.</remarks>
internal sealed class StepShapePrice
{
    /// <summary>Weight of the previous recording price per new recording.</summary>
    private const double Smoothing = 0.8;

    private readonly StepCostModel _rows = new(keepOutliers: true);
    private double _recordMs;
    private int _recordings;

    /// <summary>Whether both prices were measured (until then <see cref="Pays"/> is false).</summary>
    public bool Priced => _rows.Warm && _recordings > 0;

    /// <summary>Measured milliseconds of one more row in a step (the prior before <see cref="Priced"/>).</summary>
    public double RowMs => _rows.PerRowMs;

    /// <summary>Measured milliseconds of recording a new step shape (0 before one was seen).</summary>
    public double RecordMs => _recordMs;

    /// <summary>Adds a step: the rows it ran (pad rows included), its time in milliseconds and the device's timings of it.</summary>
    public void Observe(int rows, double ms, SegmentRunTimings timings)
    {
        if (rows <= 0 || ms <= 0)
        {
            return;
        }

        if (timings.Recorded && timings.RecordMs > 0)
        {
            _recordMs = _recordings == 0 ? timings.RecordMs : Smoothing * _recordMs + (1 - Smoothing) * timings.RecordMs;
            _recordings++;
        }

        _rows.Observe(rows, Math.Max(ms - (timings.Recorded ? timings.RecordMs : 0), 0.05 * ms));
    }

    /// <summary>Whether <paramref name="padRows"/> pad rows cost no more than the recording of a new shape they may save.</summary>
    public bool Pays(int padRows) => Priced && padRows * _rows.PerRowMs <= _recordMs;
}
