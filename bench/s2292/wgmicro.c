// #2292 microbenchmark (bench/s2292/README.md): per-dispatch GPU cost in wgpu-native (chains of small dispatches in one compute pass,
// timestamps at pass begin / end). Usage: wgmicro [dispatches] [reps]
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static WGPUAdapter g_adapter; static WGPUDevice g_device; static int g_mapped;
static void on_adapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void* u1, void* u2) { g_adapter = a; }
static void on_device(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void* u1, void* u2) { g_device = d; if (!d) fprintf(stderr, "device: %.*s\n", (int)m.length, m.data); }
static void on_map(WGPUMapAsyncStatus s, WGPUStringView m, void* u1, void* u2) { g_mapped = 1; }
static void on_error(WGPUDevice const* d, WGPUErrorType t, WGPUStringView m, void* u1, void* u2) { fprintf(stderr, "error: %.*s\n", (int)m.length, m.data); exit(1); }
static WGPUStringView sv(const char* s) { WGPUStringView v = { s, WGPU_STRLEN }; return v; }

static WGPUQueue q; static WGPUQuerySet qs; static WGPUBuffer resolveBuf, readBuf;
static double ts_period = 1.0;

static WGPUComputePipeline make_pipeline(const char* code, WGPUBindGroupLayout* bgl, int nbind, const int* readonly, unsigned immediates)
{
    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT; src.code = sv(code);
    WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT; smd.nextInChain = &src.chain;
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(g_device, &smd);
    WGPUBindGroupLayoutEntry e[8];
    for (int i = 0; i < nbind; i++) {
        WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT; x.binding = i; x.visibility = WGPUShaderStage_Compute;
        x.buffer.type = readonly[i] ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Storage; e[i] = x;
    }
    WGPUBindGroupLayoutDescriptor bd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT; bd.entryCount = nbind; bd.entries = e;
    *bgl = wgpuDeviceCreateBindGroupLayout(g_device, &bd);
    WGPUPipelineLayoutExtras ex = { 0 }; ex.chain.sType = (WGPUSType)WGPUSType_PipelineLayoutExtras; ex.immediateDataSize = immediates;
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = bgl;
    if (immediates) pld.nextInChain = &ex.chain;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(g_device, &pld);
    WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT; cpd.layout = pl; cpd.compute.module = sm; cpd.compute.entryPoint = sv("main");
    return wgpuDeviceCreateComputePipeline(g_device, &cpd);
}

static WGPUBuffer make_buffer(uint64_t size, WGPUBufferUsage usage)
{
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT; d.size = size; d.usage = usage; return wgpuDeviceCreateBuffer(g_device, &d);
}

static WGPUBindGroup make_group(WGPUBindGroupLayout l, int n, WGPUBuffer* b, uint64_t* off, uint64_t* size)
{
    WGPUBindGroupEntry e[8];
    for (int i = 0; i < n; i++) { WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT; x.binding = i; x.buffer = b[i]; x.offset = off ? off[i] : 0; x.size = size ? size[i] : WGPU_WHOLE_SIZE; e[i] = x; }
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT; d.layout = l; d.entryCount = n; d.entries = e; return wgpuDeviceCreateBindGroup(g_device, &d);
}

// Runs one pass of `count` dispatches; group(i) gives the bind group of dispatch i; returns GPU us.
typedef struct { WGPUComputePipeline p; WGPUBindGroup* groups; int ngroups; unsigned groupsX; int immediates; int per_pass; } Chain;
static double run(Chain* c, int count)
{
    WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, &ed);
    WGPUPassTimestampWrites tw = WGPU_PASS_TIMESTAMP_WRITES_INIT; tw.querySet = qs; tw.beginningOfPassWriteIndex = 0; tw.endOfPassWriteIndex = 1;
    WGPUComputePassDescriptor pd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT; pd.timestampWrites = &tw;
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
    wgpuComputePassEncoderSetPipeline(pass, c->p);
    for (int i = 0; i < count; i++) {
        wgpuComputePassEncoderSetBindGroup(pass, 0, c->groups[i % c->ngroups], 0, NULL);
        if (c->immediates) { unsigned v[4] = { 0, 64u * (unsigned)(i % 16), 0, 0 }; wgpuComputePassEncoderSetImmediates(pass, 0, 16, v); }
        wgpuComputePassEncoderDispatchWorkgroups(pass, c->groupsX, 1, 1);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuCommandEncoderResolveQuerySet(enc, qs, 0, 2, resolveBuf, 0);
    wgpuCommandEncoderCopyBufferToBuffer(enc, resolveBuf, 0, readBuf, 0, 16);
    WGPUCommandBufferDescriptor cbd = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuQueueSubmit(q, 1, &cb);
    WGPUBufferMapCallbackInfo mi = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT; mi.mode = WGPUCallbackMode_AllowProcessEvents; mi.callback = on_map;
    g_mapped = 0; wgpuBufferMapAsync(readBuf, WGPUMapMode_Read, 0, 16, mi);
    while (!g_mapped) wgpuDevicePoll(g_device, 1, NULL);
    const uint64_t* t = wgpuBufferGetConstMappedRange(readBuf, 0, 16);
    double us = (double)(t[1] - t[0]) * ts_period / 1000.0;
    wgpuBufferUnmap(readBuf);
    wgpuCommandBufferRelease(cb); wgpuComputePassEncoderRelease(pass); wgpuCommandEncoderRelease(enc);
    return us;
}

static int cmp(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return x < y ? -1 : x > y; }
static void measure(const char* name, Chain* c, int count, int reps)
{
    double v[256]; run(c, count);
    for (int r = 0; r < reps; r++) v[r] = run(c, count);
    qsort(v, reps, sizeof v[0], cmp);
    printf("%-62s %7.3f us/dispatch (median; min %.3f)\n", name, v[reps / 2] / count, v[0] / count);
}

int main(int argc, char** argv)
{
    int count = argc > 1 ? atoi(argv[1]) : 400, reps = argc > 2 ? atoi(argv[2]) : 31;
    WGPUInstance inst = wgpuCreateInstance(NULL);
    WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT; ao.powerPreference = WGPUPowerPreference_HighPerformance; ao.backendType = WGPUBackendType_Vulkan;
    WGPURequestAdapterCallbackInfo aci = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT; aci.mode = WGPUCallbackMode_AllowProcessEvents; aci.callback = on_adapter;
    wgpuInstanceRequestAdapter(inst, &ao, aci); while (!g_adapter) wgpuInstanceProcessEvents(inst);
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT; wgpuAdapterGetInfo(g_adapter, &info); printf("adapter: %.*s\n", (int)info.device.length, info.device.data);
    WGPUFeatureName feats[2] = { WGPUFeatureName_TimestampQuery, (WGPUFeatureName)WGPUNativeFeature_Immediates };
    WGPUNativeLimits nl = { 0 }; nl.chain.sType = (WGPUSType)WGPUSType_NativeLimits; nl.maxImmediateSize = 128;
    WGPULimits lim = WGPU_LIMITS_INIT; lim.nextInChain = &nl.chain;
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT; dd.requiredFeatureCount = 2; dd.requiredFeatures = feats; dd.requiredLimits = &lim;
    dd.uncapturedErrorCallbackInfo.callback = on_error;
    WGPURequestDeviceCallbackInfo dci = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT; dci.mode = WGPUCallbackMode_AllowProcessEvents; dci.callback = on_device;
    wgpuAdapterRequestDevice(g_adapter, &dd, dci); while (!g_device) wgpuInstanceProcessEvents(inst);
    q = wgpuDeviceGetQueue(g_device);
    WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT; qd.type = WGPUQueryType_Timestamp; qd.count = 2; qs = wgpuDeviceCreateQuerySet(g_device, &qd);
    resolveBuf = make_buffer(256, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
    readBuf = make_buffer(256, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);

    enum { NB = 512 };
    WGPUBuffer data = make_buffer(1 << 24, WGPUBufferUsage_Storage);
    WGPUBuffer own[NB]; for (int i = 0; i < NB; i++) own[i] = make_buffer(1 << 16, WGPUBufferUsage_Storage);
    WGPUBuffer params = make_buffer(256 * NB, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    unsigned* pv = calloc(64 * NB, 4); for (int i = 0; i < NB; i++) { pv[64 * i + 1] = 64u * (unsigned)(i % 16); } wgpuQueueWriteBuffer(q, params, 0, pv, 256 * NB);

    const char* k_rw =
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n"
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g: vec3<u32>) { o[g.x] = o[g.x] + 1u; }\n";
    const char* k_params =
        "@group(0) @binding(0) var<storage, read> p: array<u32>;\n"
        "@group(0) @binding(1) var<storage, read_write> o: array<u32>;\n"
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let b = p[1]; o[b + g.x] = o[b + g.x] + 1u; }\n";
    const char* k_imm =
        "struct Imm { a: u32, b: u32, c: u32, d: u32 }\n"
        "var<immediate> imm: Imm;\n"
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n"
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let b = imm.b; o[b + g.x] = o[b + g.x] + 1u; }\n";
    int ro1[1] = { 0 }, ro2[2] = { 1, 0 };
    WGPUBindGroupLayout l_rw, l_params, l_imm;
    WGPUComputePipeline p_rw = make_pipeline(k_rw, &l_rw, 1, ro1, 0);
    WGPUComputePipeline p_params = make_pipeline(k_params, &l_params, 2, ro2, 0);
    WGPUComputePipeline p_imm = make_pipeline(k_imm, &l_imm, 1, ro1, 16);

    static WGPUBindGroup same[1], ownG[NB], sameBufMany[NB], parSame[NB], parOwn[NB], immSame[1];
    same[0] = make_group(l_rw, 1, &data, NULL, NULL);
    for (int i = 0; i < NB; i++) {
        ownG[i] = make_group(l_rw, 1, &own[i], NULL, NULL);
        sameBufMany[i] = make_group(l_rw, 1, &data, NULL, NULL);
        WGPUBuffer b2[2] = { params, data }; uint64_t off[2] = { 256u * i, 0 }, sz[2] = { 256, WGPU_WHOLE_SIZE };
        parSame[i] = make_group(l_params, 2, b2, off, sz);
        WGPUBuffer b3[2] = { params, own[i] };
        parOwn[i] = make_group(l_params, 2, b3, off, sz);
    }
    immSame[0] = make_group(l_imm, 1, &data, NULL, NULL);
    unsigned gx = argc > 3 ? (unsigned)atoi(argv[3]) : 48;
    Chain c1 = { p_rw, same, 1, gx, 0 };          measure("rw, one bind group, one buffer (barrier each)", &c1, count, reps);
    Chain c2 = { p_rw, sameBufMany, NB, gx, 0 };  measure("rw, a bind group per dispatch, one buffer (barrier each)", &c2, count, reps);
    Chain c3 = { p_rw, ownG, NB, gx, 0 };         measure("rw, a bind group per dispatch, own buffer (no barrier)", &c3, count, reps);
    Chain c4 = { p_params, parSame, NB, gx, 0 };  measure("params from storage, group per dispatch, one buffer (barrier)", &c4, count, reps);
    Chain c5 = { p_params, parOwn, NB, gx, 0 };   measure("params from storage, group per dispatch, own buffer (no barrier)", &c5, count, reps);
    Chain c6 = { p_imm, immSame, 1, gx, 1 };      measure("params as immediates, one group, one buffer (barrier)", &c6, count, reps);
    return 0;
}
