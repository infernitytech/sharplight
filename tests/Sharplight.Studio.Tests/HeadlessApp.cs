using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Threading;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Studio <see cref="App"/> on Avalonia's headless platform with Skia rendering (so frames can be captured). Tests run their UI
/// code with <see cref="RunAsync"/> on the session's UI thread (one session for the test run).
/// </summary>
public static class HeadlessApp
{
    private static readonly Lazy<HeadlessUnitTestSession> s_session = new(() => HeadlessUnitTestSession.StartNew(typeof(HeadlessApp)));

    /// <summary>Used by <see cref="HeadlessUnitTestSession.StartNew(Type)"/> to configure the application.</summary>
    public static AppBuilder BuildAvaloniaApp() => AppBuilder.Configure<App>()
        .UseSkia()
        .WithInterFont()
        .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false });

    /// <summary>
    /// How long one UI action may run once it has started (<c>SHARPLIGHT_STUDIO_UI_TIMEOUT_S</c>, default 180 s; the slowest take ~10 s).
    /// The session runs one action at a time, so time spent waiting behind other collections' actions doesn't count.
    /// </summary>
    private static readonly TimeSpan s_actionLimit = TimeSpan.FromSeconds(
        int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_UI_TIMEOUT_S"), out int seconds) && seconds > 0 ? seconds : 180);

    private static readonly TaskCompletionSource s_stuck = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private static string? s_stuckTest;

    /// <summary>
    /// Runs <paramref name="action"/> on the session's UI thread. An action that does not finish within <see cref="s_actionLimit"/> fails its test
    /// (a deadlock on the UI thread), and every later UI test fails at once instead of queueing behind it, so the run ends with failures rather
    /// than hanging (#762).
    /// </summary>
    public static async Task RunAsync(Func<Task> action)
    {
        if (s_stuckTest is { } stuck)
        {
            throw new TimeoutException($"Not run: the UI thread is still stuck in {stuck}.");
        }

        string test = TestContext.Current.Test?.TestDisplayName ?? "a UI test";
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var run = s_session.Value.Dispatch(async () =>
        {
            started.TrySetResult();
            await action();
            return true;
        }, TestContext.Current.CancellationToken);
        await Task.WhenAny(started.Task, run, s_stuck.Task);
        if (!started.Task.IsCompleted && !run.IsCompleted)
        {
            throw new TimeoutException($"Not run: the UI thread is still stuck in {s_stuckTest}.");
        }

        try
        {
            await run.WaitAsync(s_actionLimit);
        }
        catch (TimeoutException) when (!run.IsCompleted)
        {
            s_stuckTest = test;
            s_stuck.TrySetResult();
            throw new TimeoutException($"{test} did not finish on the UI thread within {s_actionLimit.TotalSeconds:F0} s (a deadlock?); later UI tests fail at once.");
        }
    }

    /// <summary>
    /// Renders until <paramref name="condition"/> holds (at most 40 passes, 4-20 s depending on the window). It returns quietly when the condition never holds, so
    /// assert what the test relies on afterwards: a condition that never comes true silently costs the whole budget (#762 found two such waits).
    /// </summary>
    public static async Task WaitForAsync(Window window, Func<bool> condition)
    {
        for (int i = 0; i < 40 && !condition(); i++)
        {
            await RenderAsync(window);
        }
    }

    /// <summary>Runs pending UI work and layout passes (the headless platform has no render loop driving layout).</summary>
    public static async Task RenderAsync(Window window)
    {
        for (int i = 0; i < 3; i++)
        {
            Dispatcher.UIThread.RunJobs();
            await Task.Delay(30);
            window.UpdateLayout();
        }

        Dispatcher.UIThread.RunJobs();
    }
}
