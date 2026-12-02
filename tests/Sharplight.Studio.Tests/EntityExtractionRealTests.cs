using Sharplight.Llm.Classification;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Tests;

/// <summary>
/// A GLiNER folder on the real engine runtime (#833): the library calls it an entity extraction model and the runtime loads it as one, serving
/// <see cref="IEntityExtractor"/> (<c>~/models/hf/gliner/tiny-random-gliner</c> of artifact <c>models/gliner-issue-771.tar.gz</c>, skipped without it;
/// random weights, so only the wiring is checked).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class EntityExtractionRealTests
{
    [Fact]
    public async Task AGlinerFolder_LoadsAsAnEntityExtractor()
    {
        string folder = RealStudioSession.Require("hf/gliner/tiny-random-gliner");
        var ct = TestContext.Current.CancellationToken;
        string kind = ModelInspector.Inspect(folder).Kind;
        Assert.Equal(ModelKinds.EntityExtraction, kind);
        using var session = new RealStudioSession();
        var device = session.Runtime.Devices.First(candidate => !candidate.IsGpu);
        var model = await session.Runtime.LoadAsync(new ModelLoadRequest("gliner", folder, new LoadSettings { DeviceId = device.Id }, [], Kind: kind), null, ct);

        using var lease = await model.AcquireClientAsync<IEntityExtractor>(ct);
        const string Text = "Ada Lovelace moved to Paris.";
        var result = (await lease.Client.ExtractAsync([Text], ["person", "city"], new EntityExtractionOptions { Threshold = 0f }, ct))[0];

        Assert.NotEmpty(result.Entities);
        Assert.All(result.Entities, entity => Assert.Equal(Text[entity.Start..entity.End], entity.Text));
        Assert.True(result.TokenCount > 0);
    }
}
