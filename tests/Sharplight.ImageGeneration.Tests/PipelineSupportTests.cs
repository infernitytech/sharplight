using Sharplight.Import.Diffusers;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>Which Diffusers pipelines the importer says it can load, judged from the repository's pipeline class and components.</summary>
public sealed class PipelineSupportTests
{
    [Theory]
    [InlineData("StableDiffusionPipeline", "unet,vae", true)]
    [InlineData("StableDiffusionXLPipeline", "unet,vae,text_encoder_2", true)]
    [InlineData("FluxPipeline", "transformer,vae", true)]
    [InlineData("WanPipeline", "transformer,vae", true)]
    [InlineData("WanPipeline", "transformer,transformer_2,vae", true)]
    [InlineData("WanImageToVideoPipeline", "transformer,transformer_2,vae", true)]
    [InlineData("WanImageToVideoPipeline", "transformer,image_encoder,vae", true)]
    [InlineData("HunyuanVideoPipeline", "transformer,vae,text_encoder,text_encoder_2", true)]
    [InlineData("StableDiffusion3Pipeline", "transformer,vae", true)]
    [InlineData("ChromaPipeline", "transformer,vae", true)]
    [InlineData("ZImagePipeline", "transformer,vae", true)]
    [InlineData("QwenImagePipeline", "transformer,vae", true)]
    [InlineData("QwenImageEditPipeline", "transformer,vae", true)]
    [InlineData("QwenImageEditPlusPipeline", "transformer,vae,processor", true)]
    [InlineData("StableDiffusionInstructPix2PixPipeline", "unet,vae", true)]
    [InlineData("StableDiffusionInpaintPipeline", "unet,vae", true)]
    [InlineData("QwenImage21Pipeline", "transformer,vae", true)]
    [InlineData("Flux2KleinPipeline", "transformer,vae", true)]
    [InlineData("Flux2Pipeline", "transformer,vae", true)]
    [InlineData("FluxKontextPipeline", "transformer,vae", true)]
    [InlineData("Krea2Pipeline", "transformer,vae", true)]
    [InlineData("LTXPipeline", "transformer,vae,text_encoder", true)]
    [InlineData("CogVideoXPipeline", "transformer,vae,text_encoder", true)]
    [InlineData("CogVideoXImageToVideoPipeline", "transformer,vae", false)]
    [InlineData("MochiPipeline", "transformer,vae,text_encoder", true)]
    [InlineData("AllegroPipeline", "transformer,vae", false)]
    public void ClassifiesPipelines(string pipelineClass, string components, bool supported)
    {
        var support = new DiffusersImporter().ClassifyPipeline(pipelineClass, components.Split(','));

        Assert.NotNull(support);
        Assert.Equal(supported, support.Supported);
        Assert.Equal(supported, support.Reason.Length == 0);
    }

    [Fact]
    public void UnknownKindOfIndex_IsNotJudged()
    {
        Assert.Null(new DiffusersImporter().ClassifyPipeline("SomeTransformersThing", []));
    }
}
