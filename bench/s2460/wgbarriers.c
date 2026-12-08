// #2460 probe (bench/s2460/README.md): which dispatches wgpu-native (v29, Vulkan backend) separates with a barrier. 100 batches of three
// "member" dispatches (each reads one shared buffer read-only and writes a buffer of its own) and a "combiner" (reads the three, writes
// the shared one). Variants: 0 one compute pass; 1 an empty transition dispatch (no workgroups) binding the four buffers before each
// batch; 2 the same with one workgroup; 3 a compute pass per batch and per combiner; 4 one pass, each batch writing three buffers of
// its own (new to the pass). Count the barriers with bench/s2292's layer
// (BL_COUNT=1). Usage: wgbarriers <variant>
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

// Runs the steps (a new compute pass where newpass is set) between pass timestamps; returns GPU us.
typedef struct { WGPUComputePipeline p; WGPUBindGroup g; unsigned gx; int newpass; } Step;
static double run_steps(Step* s, int n)
{
    WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, &ed);
    WGPUPassTimestampWrites tw = WGPU_PASS_TIMESTAMP_WRITES_INIT; tw.querySet = qs; tw.beginningOfPassWriteIndex = 0; tw.endOfPassWriteIndex = 1;
    WGPUComputePassDescriptor pd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT; pd.timestampWrites = &tw;
    WGPUPassTimestampWrites tw0 = tw, tw1 = tw; tw0.endOfPassWriteIndex = WGPU_QUERY_SET_INDEX_UNDEFINED; tw1.beginningOfPassWriteIndex = WGPU_QUERY_SET_INDEX_UNDEFINED;
    int passes = 1; for (int i = 1; i < n; i++) passes += s[i].newpass;
    int pi = 0;
    WGPUComputePassDescriptor pd0 = pd; pd0.timestampWrites = passes > 1 ? &tw0 : &tw;
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd0);
    for (int i = 0; i < n; i++) {
        if (i > 0 && s[i].newpass) { wgpuComputePassEncoderEnd(pass); pi++; WGPUComputePassDescriptor pdx = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT; if (pi == passes - 1) pdx.timestampWrites = &tw1; pass = wgpuCommandEncoderBeginComputePass(enc, &pdx); }
        wgpuComputePassEncoderSetPipeline(pass, s[i].p); wgpuComputePassEncoderSetBindGroup(pass, 0, s[i].g, 0, NULL); wgpuComputePassEncoderDispatchWorkgroups(pass, s[i].gx, 1, 1); }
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
    return us;
}
int main(int argc, char** argv)
{
    int variant = atoi(argv[1]); int batches = 100, k = 3;
    WGPUInstance inst = wgpuCreateInstance(NULL);
    WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT; ao.powerPreference = WGPUPowerPreference_HighPerformance; ao.backendType = WGPUBackendType_Vulkan;
    WGPURequestAdapterCallbackInfo aci = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT; aci.mode = WGPUCallbackMode_AllowProcessEvents; aci.callback = on_adapter;
    wgpuInstanceRequestAdapter(inst, &ao, aci); while (!g_adapter) wgpuInstanceProcessEvents(inst);
    WGPUFeatureName feats[1] = { WGPUFeatureName_TimestampQuery };
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT; dd.requiredFeatureCount = 1; dd.requiredFeatures = feats;
    dd.uncapturedErrorCallbackInfo.callback = on_error;
    WGPURequestDeviceCallbackInfo dci = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT; dci.mode = WGPUCallbackMode_AllowProcessEvents; dci.callback = on_device;
    wgpuAdapterRequestDevice(g_adapter, &dd, dci); while (!g_device) wgpuInstanceProcessEvents(inst);
    q = wgpuDeviceGetQueue(g_device);
    WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT; qd.type = WGPUQueryType_Timestamp; qd.count = 2; qs = wgpuDeviceCreateQuerySet(g_device, &qd);
    resolveBuf = make_buffer(256, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
    readBuf = make_buffer(256, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    WGPUBuffer in = make_buffer(1<<20, WGPUBufferUsage_Storage), out[3];
    for (int i = 0; i < 3; i++) out[i] = make_buffer(1<<20, WGPUBufferUsage_Storage);
    // member: reads in (ro), writes out (rw)
    const char* k_m = "@group(0) @binding(0) var<storage, read> a: array<u32>;\n@group(0) @binding(1) var<storage, read_write> o: array<u32>;\n"
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g: vec3<u32>) { o[g.x] = a[g.x] + 1u; }\n";
    // combiner: reads out0..2, writes in
    const char* k_c = "@group(0) @binding(0) var<storage, read_write> a: array<u32>;\n@group(0) @binding(1) var<storage, read> x: array<u32>;\n@group(0) @binding(2) var<storage, read> y: array<u32>;\n@group(0) @binding(3) var<storage, read> z: array<u32>;\n"
        "@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g: vec3<u32>) { a[g.x] = x[g.x] + y[g.x] + z[g.x]; }\n";
    // transition: binds in ro + 3 rw, touches nothing
    const char* k_t = "@compute @workgroup_size(1) fn main() { }\n";
    int rom[2] = {1,0}, roc[4] = {0,1,1,1}, rot[4] = {1,0,0,0};
    WGPUBindGroupLayout lm, lc, lt;
    WGPUComputePipeline pm = make_pipeline(k_m, &lm, 2, rom, 0), pc = make_pipeline(k_c, &lc, 4, roc, 0), pt = make_pipeline(k_t, &lt, 4, rot, 0);
    WGPUBindGroup gm[3], gc, gt;
    for (int i = 0; i < 3; i++) { WGPUBuffer b[2] = { in, out[i] }; gm[i] = make_group(lm, 2, b, NULL, NULL); }
    { WGPUBuffer b[4] = { in, out[0], out[1], out[2] }; gc = make_group(lc, 4, b, NULL, NULL); gt = make_group(lt, 4, b, NULL, NULL); }
    // Variant 4: every batch writes three buffers of its own (new to the pass).
    static WGPUBindGroup gm4[100][3], gc4[100];
    if (variant == 4) {
        for (int b = 0; b < batches; b++) {
            WGPUBuffer o[3]; for (int i = 0; i < 3; i++) { o[i] = make_buffer(1 << 16, WGPUBufferUsage_Storage); WGPUBuffer m[2] = { in, o[i] }; gm4[b][i] = make_group(lm, 2, m, NULL, NULL); }
            WGPUBuffer c[4] = { in, o[0], o[1], o[2] }; gc4[b] = make_group(lc, 4, c, NULL, NULL);
        }
    }
    Step s[1000]; int n = 0;
    for (int b = 0; b < batches; b++) {
        if (variant == 1 || variant == 2) { s[n].p = pt; s[n].g = gt; s[n].gx = variant == 1 ? 0 : 1; s[n].newpass = 0; n++; }
        for (int i = 0; i < k; i++) { s[n].p = pm; s[n].g = variant == 4 ? gm4[b][i] : gm[i]; s[n].gx = 48; s[n].newpass = variant == 3 && i == 0; n++; }
        s[n].p = pc; s[n].g = variant == 4 ? gc4[b] : gc; s[n].gx = 48; s[n].newpass = variant == 3; n++;
    }
    double best = 1e9; for (int r = 0; r < 21; r++) { double us = run_steps(s, n); if (us < best) best = us; }
    printf("variant %d: %d dispatches, best %.1f us\n", variant, n, best); fflush(stdout); wgpuDeviceDestroy(g_device); wgpuDeviceRelease(g_device);
    return 0;
}
