using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace Sharplight.WebGpu.Interop;

/// <summary>
/// The native-to-managed callbacks of the webgpu.h requests. Request callbacks find their <see cref="WgpuCallbackResult"/> through a
/// <see cref="GCHandle"/> in <c>userdata1</c>; the device-level callbacks find a <see cref="WebGpuErrorSink"/> the same way. They never throw.
/// </summary>
/// <remarks>
/// Browser WebAssembly (#2130): the wasm32 C ABI passes a <c>WGPUStringView</c> argument (two fields) as a pointer to a caller-owned copy,
/// but the native-to-managed thunks Mono generates for <see cref="UnmanagedCallersOnlyAttribute"/> methods hand a by-value struct parameter the
/// address of that pointer instead (the managed side then reads the pointer and the next argument as the view). There the callbacks
/// therefore declare the parameter as <c>WgpuStringView*</c>, which is the ABI's real shape; the callback info fields keep their
/// by-value type, so the browser variants are stored through a cast.
/// </remarks>
internal static unsafe class WgpuCallbacks
{
    /// <summary>True where struct arguments of callbacks arrive as pointers (browser WebAssembly).</summary>
    private static readonly bool s_indirectStructs = OperatingSystem.IsBrowser();

    /// <summary>Callback info for <c>wgpuInstanceRequestAdapter</c>.</summary>
    /// <param name="state">The result slot; the caller keeps its handle alive until the future completed.</param>
    public static WgpuRequestAdapterCallbackInfo RequestAdapter(GCHandle state)
    {
        return new WgpuRequestAdapterCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowProcessEvents,
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<WgpuRequestAdapterStatus, nint, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<WgpuRequestAdapterStatus, nint, WgpuStringView*, nint, nint, void>)&OnRequestAdapterIndirect : &OnRequestAdapter,
            Userdata1 = GCHandle.ToIntPtr(state),
        };
    }

    /// <summary>Callback info for <c>wgpuAdapterRequestDevice</c>.</summary>
    /// <param name="state">The result slot.</param>
    public static WgpuRequestDeviceCallbackInfo RequestDevice(GCHandle state)
    {
        return new WgpuRequestDeviceCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowProcessEvents,
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<WgpuRequestDeviceStatus, nint, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<WgpuRequestDeviceStatus, nint, WgpuStringView*, nint, nint, void>)&OnRequestDeviceIndirect : &OnRequestDevice,
            Userdata1 = GCHandle.ToIntPtr(state),
        };
    }

    /// <summary>Callback info for <c>wgpuBufferMapAsync</c>.</summary>
    /// <param name="state">The result slot.</param>
    public static WgpuBufferMapCallbackInfo BufferMap(GCHandle state)
    {
        return new WgpuBufferMapCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowProcessEvents,
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<WgpuMapAsyncStatus, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<WgpuMapAsyncStatus, WgpuStringView*, nint, nint, void>)&OnBufferMapIndirect : &OnBufferMap,
            Userdata1 = GCHandle.ToIntPtr(state),
        };
    }

    /// <summary>Callback info for <c>wgpuQueueOnSubmittedWorkDone</c>.</summary>
    /// <param name="state">The result slot.</param>
    public static WgpuQueueWorkDoneCallbackInfo QueueWorkDone(GCHandle state)
    {
        return new WgpuQueueWorkDoneCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowProcessEvents,
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<WgpuQueueWorkDoneStatus, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<WgpuQueueWorkDoneStatus, WgpuStringView*, nint, nint, void>)&OnQueueWorkDoneIndirect : &OnQueueWorkDone,
            Userdata1 = GCHandle.ToIntPtr(state),
        };
    }

    /// <summary>Callback info for <c>wgpuDevicePopErrorScope</c>.</summary>
    /// <param name="state">The result slot.</param>
    public static WgpuPopErrorScopeCallbackInfo PopErrorScope(GCHandle state)
    {
        return new WgpuPopErrorScopeCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowProcessEvents,
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<WgpuPopErrorScopeStatus, WgpuErrorType, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<WgpuPopErrorScopeStatus, WgpuErrorType, WgpuStringView*, nint, nint, void>)&OnPopErrorScopeIndirect : &OnPopErrorScope,
            Userdata1 = GCHandle.ToIntPtr(state),
        };
    }

    /// <summary>Callback info for <c>wgpuShaderModuleGetCompilationInfo</c>.</summary>
    /// <param name="state">The result slot; the message holds the compilation messages, one per line.</param>
    public static WgpuCompilationInfoCallbackInfo CompilationInfo(GCHandle state)
    {
        return new WgpuCompilationInfoCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowProcessEvents,
            Callback = &OnCompilationInfo,
            Userdata1 = GCHandle.ToIntPtr(state),
        };
    }

    /// <summary>The device-lost callback info of a device descriptor.</summary>
    /// <param name="sink">The error sink; its handle outlives the device.</param>
    public static WgpuDeviceLostCallbackInfo DeviceLost(GCHandle sink)
    {
        return new WgpuDeviceLostCallbackInfo
        {
            Mode = WgpuCallbackMode.AllowSpontaneous,
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<nint*, WgpuDeviceLostReason, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<nint*, WgpuDeviceLostReason, WgpuStringView*, nint, nint, void>)&OnDeviceLostIndirect : &OnDeviceLost,
            Userdata1 = GCHandle.ToIntPtr(sink),
        };
    }

    /// <summary>The uncaptured-error callback info of a device descriptor.</summary>
    /// <param name="sink">The error sink; its handle outlives the device.</param>
    public static WgpuUncapturedErrorCallbackInfo UncapturedError(GCHandle sink)
    {
        return new WgpuUncapturedErrorCallbackInfo
        {
            Callback = s_indirectStructs ? (delegate* unmanaged[Cdecl]<nint*, WgpuErrorType, WgpuStringView, nint, nint, void>)(void*)(delegate* unmanaged[Cdecl]<nint*, WgpuErrorType, WgpuStringView*, nint, nint, void>)&OnUncapturedErrorIndirect : &OnUncapturedError,
            Userdata1 = GCHandle.ToIntPtr(sink),
        };
    }

    /// <summary>Reads a string view as text; a length of <see cref="WgpuApi.StringLength"/> means null-terminated.</summary>
    /// <param name="view">The view; null data reads as null.</param>
    public static string? Text(WgpuStringView view)
    {
        if (view.Data == null)
        {
            return null;
        }

        if (view.Length == WgpuApi.StringLength)
        {
            return Marshal.PtrToStringUTF8((nint)view.Data);
        }

        return Encoding.UTF8.GetString(view.Data, (int)view.Length);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnRequestAdapter(WgpuRequestAdapterStatus status, nint adapter, WgpuStringView message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, adapter, WgpuErrorType.NoError, Text(message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnRequestDevice(WgpuRequestDeviceStatus status, nint device, WgpuStringView message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, device, WgpuErrorType.NoError, Text(message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnBufferMap(WgpuMapAsyncStatus status, WgpuStringView message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, 0, WgpuErrorType.NoError, Text(message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnQueueWorkDone(WgpuQueueWorkDoneStatus status, WgpuStringView message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, 0, WgpuErrorType.NoError, Text(message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnPopErrorScope(WgpuPopErrorScopeStatus status, WgpuErrorType type, WgpuStringView message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, 0, type, Text(message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnCompilationInfo(WgpuCompilationInfoRequestStatus status, WgpuCompilationInfo* info, nint userdata1, nint userdata2)
    {
        StringBuilder text = new();
        for (nuint i = 0; info != null && i < info->MessageCount; i++)
        {
            WgpuCompilationMessage entry = info->Messages[i];
            text.Append(entry.Type).Append(" (").Append(entry.LineNum).Append(':').Append(entry.LinePos).Append("): ").AppendLine(Text(entry.Message));
        }

        Result(userdata1)?.Complete((int)status, 0, WgpuErrorType.NoError, text.ToString());
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnDeviceLost(nint* device, WgpuDeviceLostReason reason, WgpuStringView message, nint userdata1, nint userdata2)
    {
        ReportDeviceLost(reason, message, userdata1);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnUncapturedError(nint* device, WgpuErrorType type, WgpuStringView message, nint userdata1, nint userdata2)
    {
        Sink(userdata1)?.Report($"WebGPU {type} error: {Text(message)}");
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnRequestAdapterIndirect(WgpuRequestAdapterStatus status, nint adapter, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, adapter, WgpuErrorType.NoError, Text(*message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnRequestDeviceIndirect(WgpuRequestDeviceStatus status, nint device, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, device, WgpuErrorType.NoError, Text(*message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnBufferMapIndirect(WgpuMapAsyncStatus status, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, 0, WgpuErrorType.NoError, Text(*message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnQueueWorkDoneIndirect(WgpuQueueWorkDoneStatus status, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, 0, WgpuErrorType.NoError, Text(*message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnPopErrorScopeIndirect(WgpuPopErrorScopeStatus status, WgpuErrorType type, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        Result(userdata1)?.Complete((int)status, 0, type, Text(*message));
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnDeviceLostIndirect(nint* device, WgpuDeviceLostReason reason, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        ReportDeviceLost(reason, *message, userdata1);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnUncapturedErrorIndirect(nint* device, WgpuErrorType type, WgpuStringView* message, nint userdata1, nint userdata2)
    {
        Sink(userdata1)?.Report($"WebGPU {type} error: {Text(*message)}");
    }

    private static void ReportDeviceLost(WgpuDeviceLostReason reason, WgpuStringView message, nint userdata1)
    {
        if (reason == WgpuDeviceLostReason.Destroyed || reason == WgpuDeviceLostReason.CallbackCancelled)
        {
            return;
        }

        Sink(userdata1)?.ReportLost($"WebGPU device lost ({reason}): {Text(message)}");
    }

    private static WgpuCallbackResult? Result(nint userdata)
    {
        return userdata == 0 ? null : GCHandle.FromIntPtr(userdata).Target as WgpuCallbackResult;
    }

    private static WebGpuErrorSink? Sink(nint userdata)
    {
        return userdata == 0 ? null : GCHandle.FromIntPtr(userdata).Target as WebGpuErrorSink;
    }
}
