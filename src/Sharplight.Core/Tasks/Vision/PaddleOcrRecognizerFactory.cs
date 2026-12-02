using Sharplight.Architectures;
using Sharplight.Models;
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
}
