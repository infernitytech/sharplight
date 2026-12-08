// Diagnostic Vulkan layer of #2292 (bench/s2292/README.md): sits between a Vulkan application (wgpu-native's Vulkan backend, the Vulkan
// provider) and the driver to time and rewrite what reaches the GPU. Not part of any build; see build.sh. Environment:
//   BL_MODE      0 pass-through (default); compute-to-compute barriers: 1 compute-only stage masks, 2 = 1 with one global memory barrier
//                instead of the buffer barriers, 4 a global memory barrier with the original stages, 3 dropped (wrong results: a bound only)
//   BL_FORCE=1   a compute-to-compute barrier before every vkCmdDispatch (the Vulkan provider with WebGPU's ordering)
//   BL_NOROBUST  1 robustBufferAccess2 off, 2 also robustBufferAccess off (in vkCreateDevice)
//   BL_TIMELINE  1 timestamps at the start / end of every command buffer of the last device created; prints per cluster of command
//                buffers (split at GPU gaps > 40 us, i.e. one decode step) its span, busy and idle time; 2 also the command buffers of a few
//   BL_GAP_US=n  (with BL_TIMELINE) clusters split at GPU gaps > n us instead of 40, so a decode step whose GPU waits longer for the host
//                inside the step (large submissions, #2461) stays one cluster, its waits counted as idle
//   BL_DUMP=dir  writes every shader module's SPIR-V to dir/<fnv1a-64>.spv; BL_SUBST=dir replaces a module by dir/<same name>.spv
//   BL_COUNT=1   prints barrier and dispatch counts at vkDestroyDevice or process exit (barriers between two dispatches apart)
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static PFN_vkGetInstanceProcAddr next_gipa;
static PFN_vkGetDeviceProcAddr next_gdpa;
static PFN_vkCmdPipelineBarrier next_barrier;
static PFN_vkDestroyDevice next_destroy_device;
static PFN_vkCreateShaderModule next_csm;
static unsigned long long fnv(const void* d, size_t n) { const unsigned char* p = d; unsigned long long h = 1469598103934665603ULL; for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; } return h; }
static VKAPI_ATTR VkResult VKAPI_CALL bl_CreateShaderModule(VkDevice dev, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks* a, VkShaderModule* sm)
{
    unsigned long long h = fnv(ci->pCode, ci->codeSize);
    char path[1024];
    const char* dump = getenv("BL_DUMP");
    if (dump) { snprintf(path, sizeof path, "%s/%016llx.spv", dump, h); FILE* f = fopen(path, "wb"); if (f) { fwrite(ci->pCode, 1, ci->codeSize, f); fclose(f); } }
    const char* sub = getenv("BL_SUBST");
    if (sub) {
        snprintf(path, sizeof path, "%s/%016llx.spv", sub, h);
        FILE* f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
            void* buf = malloc(n); fread(buf, 1, n, f); fclose(f);
            VkShaderModuleCreateInfo c2 = *ci; c2.pCode = buf; c2.codeSize = n;
            VkResult r = next_csm(dev, &c2, a, sm); free(buf);
            if (getenv("BL_COUNT")) { fprintf(stderr, "[barrier_layer] substituted %016llx: %d\n", h, r); }
            return r;
        }
    }
    return next_csm(dev, ci, a, sm);
}
static int mode = -1;
// GPU timeline (BL_TIMELINE=1): timestamps at the start / end of every command buffer.
#define TL_PAIRS 65536
static VkDevice tl_dev; static VkQueryPool tl_pool; static int tl_on = -1;
static PFN_vkBeginCommandBuffer next_begin; static PFN_vkEndCommandBuffer next_end; static PFN_vkQueueSubmit next_submit;
static PFN_vkCmdWriteTimestamp next_ts; static PFN_vkCmdResetQueryPool next_reset; static PFN_vkGetQueryPoolResults next_results;
static PFN_vkCreateQueryPool next_cqp; static PFN_vkDeviceWaitIdle next_wait;
static unsigned tl_next; static struct { VkCommandBuffer cb; unsigned idx; } tl_open[4096]; static int tl_nopen;
static unsigned tl_order[TL_PAIRS]; static unsigned tl_submitted; static unsigned tl_reported;
static double tl_period = 1.0;
static void tl_report(int final);
// Barriers between two dispatches and dispatches recorded per timed command buffer (BL_TIMELINE; the cluster lines sum them, #2460).
static unsigned tl_barriers[TL_PAIRS / 2], tl_dispatches[TL_PAIRS / 2];
static unsigned tl_idx_of(VkCommandBuffer cb);

static long n_in, n_rewritten, n_dispatch, n_empty, n_ordered;
// BL_COUNT also reports at process exit: wgpu-native does not destroy its device before the process ends (#2460). A barrier that
// directly follows a dispatch (n_ordered) is one between two dispatches; the others start a command buffer or follow a copy.
static int bl_last_dispatch;

static int get_mode(void) { if (mode < 0) { const char* m = getenv("BL_MODE"); mode = m ? atoi(m) : 0; } return mode; }

static const VkPipelineStageFlags GFX = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;

static VKAPI_ATTR void VKAPI_CALL bl_CmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
    VkDependencyFlags dep, uint32_t mc, const VkMemoryBarrier* mb, uint32_t bc, const VkBufferMemoryBarrier* bb,
    uint32_t ic, const VkImageMemoryBarrier* ib)
{
    int m = get_mode();
    n_in++;
    if (bl_last_dispatch) { n_ordered++; if (tl_on > 0 && tl_pool) { unsigned idx = tl_idx_of(cb); if (idx != ~0u) tl_barriers[idx]++; } }
    bl_last_dispatch = 0;
    int computeOnly = ic == 0 && (src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
        && !(src & VK_PIPELINE_STAGE_TRANSFER_BIT) && !(dst & VK_PIPELINE_STAGE_TRANSFER_BIT) && !(dst & VK_PIPELINE_STAGE_HOST_BIT);
    if (m == 0 || !computeOnly) { next_barrier(cb, src, dst, dep, mc, mb, bc, bb, ic, ib); return; }
    n_rewritten++;
    if (m == 3) { return; }
    VkPipelineStageFlags s = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, d = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (m == 1) { next_barrier(cb, s, d, dep, mc, mb, bc, bb, ic, ib); return; }
    VkMemoryBarrier g = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    if (m == 4) { s = src; d = dst; }  // global barrier but original stages
    next_barrier(cb, s, d, dep, 1, &g, 0, NULL, 0, NULL);
}

static VKAPI_ATTR VkResult VKAPI_CALL bl_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi)
{
    VkResult r = next_begin(cb, bi);
    if (tl_on > 0 && tl_pool) {
        unsigned idx = tl_next++ % (TL_PAIRS / 2);
        next_reset(cb, tl_pool, 2 * idx, 2);
        next_ts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tl_pool, 2 * idx);
        tl_barriers[idx] = tl_dispatches[idx] = 0;
        int k; for (k = 0; k < tl_nopen && tl_open[k].cb != cb; k++) {}
        if (k == tl_nopen && tl_nopen < 4096) tl_nopen++;
        tl_open[k].cb = cb; tl_open[k].idx = idx;
    }
    return r;
}
static unsigned tl_idx_of(VkCommandBuffer cb) { for (int k = 0; k < tl_nopen; k++) if (tl_open[k].cb == cb) return tl_open[k].idx; return ~0u; }
static VKAPI_ATTR VkResult VKAPI_CALL bl_EndCommandBuffer(VkCommandBuffer cb)
{
    if (tl_on > 0 && tl_pool) { unsigned idx = tl_idx_of(cb); if (idx != ~0u) next_ts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tl_pool, 2 * idx + 1); }
    return next_end(cb);
}
static VKAPI_ATTR VkResult VKAPI_CALL bl_QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo* si, VkFence f)
{
    VkResult r = next_submit(q, n, si, f);
    if (tl_on > 0 && tl_pool) {
        for (uint32_t i = 0; i < n; i++) for (uint32_t j = 0; j < si[i].commandBufferCount; j++) {
            unsigned idx = tl_idx_of(si[i].pCommandBuffers[j]); if (idx != ~0u) tl_order[tl_submitted++ % TL_PAIRS] = idx;
        }
        if (tl_submitted - tl_reported > 600) tl_report(0);
    }
    return r;
}
// Prints, per cluster of command buffers (split at GPU gaps > 40 us or BL_GAP_US): span, busy time, idle time, count.
static void tl_report(int final)
{
    unsigned from = tl_reported, to = tl_submitted - (final ? 0 : 300);
    if (to <= from) return;
    static uint64_t prevEnd = 0; static double span = 0, busy = 0; static int ncb = 0; static uint64_t clusterStart = 0;
    static unsigned nbar = 0, ndis = 0;
    static int printed = 0;
    static double splitUs = -1;
    if (splitUs < 0) { splitUs = getenv("BL_GAP_US") ? atof(getenv("BL_GAP_US")) : 40.0; }
    for (unsigned k = from; k < to; k++) {
        unsigned idx = tl_order[k % TL_PAIRS]; uint64_t t[2];
        if (next_results(tl_dev, tl_pool, 2 * idx, 2, 16, t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) continue;
        if (t[1] < t[0]) continue;
        double gapUs = prevEnd ? ((double)(int64_t)(t[0] - prevEnd)) * tl_period / 1000.0 : 1e9;
        if (gapUs > splitUs) {
            if (ncb > 0 && printed < 4000) { printf("[tl] cluster: %d cbs, span %.1f us, busy %.1f us, idle %.1f us, %u dispatches, %u barriers between dispatches\n", ncb, span, busy, span - busy, ndis, nbar); printed++; }
            clusterStart = t[0]; busy = 0; ncb = 0; nbar = 0; ndis = 0;
        }
        if (tl_on == 2 && printed >= 60 && printed < 63) printf("[tlcb] +%.1f us: %.1f us\n", (double)(t[0] - clusterStart) / 1000.0, (double)(t[1] - t[0]) / 1000.0);
        busy += (double)(t[1] - t[0]) * tl_period / 1000.0; ncb++; nbar += tl_barriers[idx]; ndis += tl_dispatches[idx];
        span = (double)(t[1] - clusterStart) * tl_period / 1000.0;
        prevEnd = t[1];
    }
    fflush(stdout);
    tl_reported = to;
}

// Prints the counts since the last report and starts over (a report per destroyed device, the rest at exit).
static void bl_print_counts(void)
{
    if (getenv("BL_COUNT") && (n_in > 0 || n_dispatch > 0)) {
        fprintf(stderr, "[barrier_layer] mode %d: %ld barriers (%ld between dispatches), %ld rewritten; %ld dispatches (%ld empty)\n",
            get_mode(), n_in, n_ordered, n_rewritten, n_dispatch, n_empty);
    }
    n_in = n_ordered = n_rewritten = n_dispatch = n_empty = 0;
}
__attribute__((destructor)) static void bl_at_exit(void) { bl_print_counts(); }

static PFN_vkCmdDispatch next_dispatch;
static VKAPI_ATTR void VKAPI_CALL bl_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z)
{
    static int force = -1; if (force < 0) { force = getenv("BL_FORCE") ? atoi(getenv("BL_FORCE")) : 0; }
    n_dispatch++;
    if (tl_on > 0 && tl_pool) { unsigned idx = tl_idx_of(cb); if (idx != ~0u) tl_dispatches[idx]++; }
    if (x == 0 || y == 0 || z == 0) { n_empty++; }
    bl_last_dispatch = 1;
    if (force) {
        VkMemoryBarrier g = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        next_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &g, 0, NULL, 0, NULL);
    }
    next_dispatch(cb, x, y, z);
}

static VKAPI_ATTR void VKAPI_CALL bl_DestroyDevice(VkDevice dev, const VkAllocationCallbacks* a)
{
    if (tl_on > 0 && tl_pool) { next_wait(dev); tl_report(1); }
    bl_print_counts();
    next_destroy_device(dev, a);
}

static VKAPI_ATTR VkResult VKAPI_CALL bl_CreateInstance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* inst)
{
    VkLayerInstanceCreateInfo* li = (VkLayerInstanceCreateInfo*)ci->pNext;
    while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO)) { li = (VkLayerInstanceCreateInfo*)li->pNext; }
    if (!li) { return VK_ERROR_INITIALIZATION_FAILED; }
    next_gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    li->u.pLayerInfo = li->u.pLayerInfo->pNext;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    return create(ci, a, inst);
}

static VKAPI_ATTR VkResult VKAPI_CALL bl_CreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* dev)
{
    VkLayerDeviceCreateInfo* li = (VkLayerDeviceCreateInfo*)ci->pNext;
    while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO)) { li = (VkLayerDeviceCreateInfo*)li->pNext; }
    if (!li) { return VK_ERROR_INITIALIZATION_FAILED; }
    PFN_vkGetInstanceProcAddr gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    next_gdpa = li->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    li->u.pLayerInfo = li->u.pLayerInfo->pNext;
    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
    const char* nr = getenv("BL_NOROBUST");
    if (nr && atoi(nr) > 0) {
        int level = atoi(nr);  // 1: robustBufferAccess2 off; 2: also robustBufferAccess off
        if (ci->pEnabledFeatures && level >= 2) { ((VkPhysicalDeviceFeatures*)ci->pEnabledFeatures)->robustBufferAccess = VK_FALSE; }
        for (VkBaseOutStructure* b = (VkBaseOutStructure*)ci->pNext; b; b = b->pNext) {
            if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 && level >= 2) { ((VkPhysicalDeviceFeatures2*)b)->features.robustBufferAccess = VK_FALSE; }
            if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT) { ((VkPhysicalDeviceRobustness2FeaturesEXT*)b)->robustBufferAccess2 = VK_FALSE; }
        }
        if (getenv("BL_COUNT")) { fprintf(stderr, "[barrier_layer] robustness off (level %d)\n", level); }
    }
    VkResult r = create(pd, ci, a, dev);
    if (r == VK_SUCCESS) {
        next_barrier = (PFN_vkCmdPipelineBarrier)next_gdpa(*dev, "vkCmdPipelineBarrier");
        next_destroy_device = (PFN_vkDestroyDevice)next_gdpa(*dev, "vkDestroyDevice");
        next_csm = (PFN_vkCreateShaderModule)next_gdpa(*dev, "vkCreateShaderModule");
        next_dispatch = (PFN_vkCmdDispatch)next_gdpa(*dev, "vkCmdDispatch");
        next_begin = (PFN_vkBeginCommandBuffer)next_gdpa(*dev, "vkBeginCommandBuffer");
        next_end = (PFN_vkEndCommandBuffer)next_gdpa(*dev, "vkEndCommandBuffer");
        next_submit = (PFN_vkQueueSubmit)next_gdpa(*dev, "vkQueueSubmit");
        next_ts = (PFN_vkCmdWriteTimestamp)next_gdpa(*dev, "vkCmdWriteTimestamp");
        next_reset = (PFN_vkCmdResetQueryPool)next_gdpa(*dev, "vkCmdResetQueryPool");
        next_results = (PFN_vkGetQueryPoolResults)next_gdpa(*dev, "vkGetQueryPoolResults");
        next_cqp = (PFN_vkCreateQueryPool)next_gdpa(*dev, "vkCreateQueryPool");
        next_wait = (PFN_vkDeviceWaitIdle)next_gdpa(*dev, "vkDeviceWaitIdle");
        if (tl_on < 0) { tl_on = getenv("BL_TIMELINE") ? atoi(getenv("BL_TIMELINE")) : 0; }
        if (tl_on > 0) {
            // The last device created gets the timeline (the run's device; earlier ones were probes).
            VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, TL_PAIRS, 0 };
            VkQueryPool pool; if (next_cqp(*dev, &qi, NULL, &pool) == VK_SUCCESS) { tl_dev = *dev; tl_pool = pool; tl_next = 0; tl_nopen = 0; tl_submitted = tl_reported = 0; }
        }
    }
    return r;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL bl_GetDeviceProcAddr(VkDevice dev, const char* name)
{
    if (!strcmp(name, "vkGetDeviceProcAddr")) { return (PFN_vkVoidFunction)bl_GetDeviceProcAddr; }
    if (!strcmp(name, "vkCmdPipelineBarrier")) { return (PFN_vkVoidFunction)bl_CmdPipelineBarrier; }
    if (!strcmp(name, "vkDestroyDevice")) { return (PFN_vkVoidFunction)bl_DestroyDevice; }
    if (!strcmp(name, "vkCreateShaderModule")) { return (PFN_vkVoidFunction)bl_CreateShaderModule; }
    if (!strcmp(name, "vkCmdDispatch")) { return (PFN_vkVoidFunction)bl_CmdDispatch; }
    if (!strcmp(name, "vkBeginCommandBuffer")) { return (PFN_vkVoidFunction)bl_BeginCommandBuffer; }
    if (!strcmp(name, "vkEndCommandBuffer")) { return (PFN_vkVoidFunction)bl_EndCommandBuffer; }
    if (!strcmp(name, "vkQueueSubmit")) { return (PFN_vkVoidFunction)bl_QueueSubmit; }
    return next_gdpa(dev, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL bl_GetInstanceProcAddr(VkInstance inst, const char* name)
{
    if (!strcmp(name, "vkGetInstanceProcAddr")) { return (PFN_vkVoidFunction)bl_GetInstanceProcAddr; }
    if (!strcmp(name, "vkCreateInstance")) { return (PFN_vkVoidFunction)bl_CreateInstance; }
    if (!strcmp(name, "vkCreateDevice")) { return (PFN_vkVoidFunction)bl_CreateDevice; }
    if (!strcmp(name, "vkGetDeviceProcAddr")) { return (PFN_vkVoidFunction)bl_GetDeviceProcAddr; }
    if (!strcmp(name, "vkCmdPipelineBarrier")) { return (PFN_vkVoidFunction)bl_CmdPipelineBarrier; }
    if (!strcmp(name, "vkDestroyDevice")) { return (PFN_vkVoidFunction)bl_DestroyDevice; }
    if (!strcmp(name, "vkCreateShaderModule")) { return (PFN_vkVoidFunction)bl_CreateShaderModule; }
    if (!strcmp(name, "vkCmdDispatch")) { return (PFN_vkVoidFunction)bl_CmdDispatch; }
    if (!strcmp(name, "vkBeginCommandBuffer")) { return (PFN_vkVoidFunction)bl_BeginCommandBuffer; }
    if (!strcmp(name, "vkEndCommandBuffer")) { return (PFN_vkVoidFunction)bl_EndCommandBuffer; }
    if (!strcmp(name, "vkQueueSubmit")) { return (PFN_vkVoidFunction)bl_QueueSubmit; }
    return next_gipa(inst, name);
}
