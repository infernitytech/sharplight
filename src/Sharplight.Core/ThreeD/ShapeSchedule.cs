using Sharplight.Models;

namespace Sharplight.ThreeD;

/// <summary>
/// The noise schedules of Hunyuan3D's shape models. The flow runs from noise at σ = 0 to data at σ = 1, so a step adds (σ' − σ) · velocity.
/// </summary>
internal sealed record ShapeSchedule(string Kind, int TrainSteps, float Shift, int ConsistencySteps)
{
    /// <summary>Reads the schedule from the scheduler component.</summary>
    public static ShapeSchedule From(ModelComponent scheduler)
        => new(scheduler.Config[ShapeDiffusionGraphs.ScheduleKey].GetString()!, scheduler.Config[ShapeDiffusionGraphs.TrainStepsKey].GetInt32(),
            scheduler.Config[ShapeDiffusionGraphs.ShiftKey].GetSingle(), scheduler.Config[ShapeDiffusionGraphs.ConsistencyStepsKey].GetInt32());

    /// <summary>
    /// The <paramref name="steps"/> + 1 noise levels, the last one 1. <c>FlowMatchEulerDiscreteScheduler</c> takes linspace(0, 1, steps), shifted, so its last
    /// step has length 0; <c>ConsistencyFlowMatchEulerDiscreteScheduler</c> picks every (distilled timesteps / steps)-th distilled timestep.
    /// </summary>
    public float[] Sigmas(int steps)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        var sigmas = new float[steps + 1];
        sigmas[steps] = 1f;
        if (Kind == ShapeDiffusionGraphs.ConsistencySchedule)
        {
            int ratio = TrainSteps / ConsistencySteps;
            for (int i = 0; i < steps; i++)
            {
                int index = (int)((double)ConsistencySteps / steps * i);
                int train = index == 0 ? 0 : (index * ratio) - 1;
                sigmas[i] = (float)((double)train / (TrainSteps - 1));
            }

            return sigmas;
        }

        for (int i = 0; i < steps; i++)
        {
            double sigma = steps == 1 ? 0 : (double)i / (steps - 1);
            sigmas[i] = (float)(Shift * sigma / (1 + ((Shift - 1) * sigma)));
        }

        return sigmas;
    }
}
