using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates <see cref="IRobotActionPredictor"/>s for pi0-FAST policies (<see cref="Pi0FastAdapter"/>).</summary>
internal sealed class Pi0FastActionPredictorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.RobotAction;

    public Type ClientType => typeof(IRobotActionPredictor);

    public bool CanCreate(TaskModel model) => Pi0FastActionPredictor.Handles(model);

    public ITaskClient Create(TaskModel model) => new Pi0FastActionPredictor(model);
}
