using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates <see cref="IRobotActionPredictor"/>s for pi0 policies (<see cref="Pi0Adapter"/>).</summary>
internal sealed class Pi0ActionPredictorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.RobotAction;

    public Type ClientType => typeof(IRobotActionPredictor);

    public bool CanCreate(TaskModel model) => Pi0ActionPredictor.Handles(model);

    public ITaskClient Create(TaskModel model) => new Pi0ActionPredictor(model);
}
