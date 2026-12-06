using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates <see cref="IRobotActionPredictor"/>s for OpenVLA-OFT policies (<see cref="OpenVlaAdapter"/> with an L1-regression action head).</summary>
internal sealed class OpenVlaOftActionPredictorFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.RobotAction;

    public Type ClientType => typeof(IRobotActionPredictor);

    public bool CanCreate(TaskModel model) => OpenVlaOftActionPredictor.Handles(model);

    public ITaskClient Create(TaskModel model) => new OpenVlaOftActionPredictor(model);
}
