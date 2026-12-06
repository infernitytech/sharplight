using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates <see cref="IRobotActionPredictor"/>s for OpenVLA-style models (<see cref="OpenVlaAdapter"/>).</summary>
internal sealed class OpenVlaActionPredictorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.RobotAction;

    public Type ClientType => typeof(IRobotActionPredictor);

    public bool CanCreate(TaskModel model) => OpenVlaActionPredictor.Handles(model);

    public ITaskClient Create(TaskModel model) => new OpenVlaActionPredictor(model);
}
