using Sharplight.Storage;
using Sharplight.Models;

namespace Sharplight.Import.Onnx;

internal sealed class MappedSliceProvider(MappedFile file) : IOnnxByteSliceProvider
{
    public IWeightSource Slice(long offset, long length) => new MappedWeightSource(file, offset, length);
}
