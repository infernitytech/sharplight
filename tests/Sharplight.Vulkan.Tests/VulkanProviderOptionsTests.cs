namespace Sharplight.Vulkan.Tests;

/// <summary>The Vulkan provider options that need no device (#1091).</summary>
public sealed class VulkanProviderOptionsTests
{
    [Fact]
    public void TheLibraryPathCannotChangeOnceTheLibraryWasResolved()
    {
        _ = VulkanLibrary.Resolve();
        Assert.Throws<InvalidOperationException>(() => new VulkanProvider(new VulkanProviderOptions { LibraryPath = "/nonexistent/libvulkan.so.1" }));
        _ = new VulkanProvider();
    }

    [Fact]
    public void ProviderNameIsPublic()
        => Assert.Equal(VulkanProvider.ProviderName, new VulkanProvider().Name);
}
