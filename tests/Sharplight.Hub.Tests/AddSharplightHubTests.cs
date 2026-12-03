using Microsoft.Extensions.DependencyInjection;

namespace Sharplight.Hub.Tests;

public sealed class AddSharplightHubTests
{
    private static ServiceCollection Services()
    {
        var services = new ServiceCollection();
        services.AddSingleton(TestHost.Converter);
        return services;
    }

    [Fact]
    public void ResolvesEveryHubService()
    {
        var services = Services();
        services.AddSharplightHub();
        using var provider = services.BuildServiceProvider();

        Assert.NotNull(provider.GetRequiredService<HubClientOptions>());
        Assert.NotNull(provider.GetRequiredService<HubClient>());
        Assert.NotNull(provider.GetRequiredService<FileDownloader>());
        Assert.NotNull(provider.GetRequiredService<ModelStore>());
        Assert.NotNull(provider.GetRequiredService<ModelPuller>());
        Assert.Same(provider.GetRequiredService<HubClient>(), provider.GetRequiredService<HubClient>());
        Assert.Null(provider.GetService<HttpClient>());
    }

    [Fact]
    public void ConfigureAdjustsTheOptions()
    {
        var services = Services();
        services.AddSharplightHub(options =>
        {
            options.Token = "secret";
            options.Endpoint = new Uri("https://mirror.example");
        });
        using var provider = services.BuildServiceProvider();

        var options = provider.GetRequiredService<HubClientOptions>();

        Assert.Equal("secret", options.Token);
        Assert.Equal(new Uri("https://mirror.example"), options.Endpoint);
        Assert.Same(options, provider.GetRequiredService<HubClient>().Options);
    }

    [Fact]
    public void IsIdempotentAndKeepsEarlierRegistrations()
    {
        using var directory = new TempDirectory();
        var store = new ModelStore(directory.Path);
        var services = Services();
        services.AddSingleton(store);
        services.AddSharplightHub(options => options.Token = "first");
        services.AddSharplightHub(options => options.Token = "second");
        int count = services.Count;
        services.AddSharplightHub();
        using var provider = services.BuildServiceProvider();

        Assert.Equal(count, services.Count);
        Assert.Equal("first", provider.GetRequiredService<HubClientOptions>().Token);
        Assert.Same(store, provider.GetRequiredService<ModelStore>());
    }
}
