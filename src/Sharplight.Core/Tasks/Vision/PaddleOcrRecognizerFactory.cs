using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>Creates <see cref="PaddleOcrRecognizerClient"/>s for PP-OCR models (a <see cref="PpOcrAdapter.RecognizerRole"/> component).</summary>
internal sealed class PaddleOcrRecognizerFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.Ocr;

    public Type ClientType => typeof(ITextRecognizer);

    public bool CanCreate(TaskModel model)
        => model.Description.TryGetComponent(PpOcrAdapter.RecognizerRole, out var recognizer) && recognizer.Graphs.Contains(PpOcrAdapter.RecognizeGraph);

    public ITaskClient Create(TaskModel model) => new PaddleOcrRecognizerClient(model);

    /// <summary>
    /// What the client holds after one page (#2469): the recognizer at its configured width and the orientation classifier (compiled at load), and the
    /// detector at its built size (960², a page of about a megapixel; the client compiles it per page size). Not counted: the detectors of further page
    /// sizes the client keeps (up to four) and recognizer graphs for lines wider than the configured width.
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        var sum = new GraphFootprint(model).Hold(PpOcrAdapter.RecognizerRole, PpOcrAdapter.RecognizeGraph);
        if (model.Description.TryGetComponent(PpOcrAdapter.OrientationRole, out _))
        {
            sum.Hold(PpOcrAdapter.OrientationRole, PpOcrAdapter.OrientGraph);
        }

        if (model.Description.TryGetComponent(PpOcrAdapter.DetectorRole, out _))
        {
            sum.Hold(PpOcrAdapter.DetectorRole, PpOcrAdapter.DetectGraph);
        }

        return sum.Total;
    }
}
