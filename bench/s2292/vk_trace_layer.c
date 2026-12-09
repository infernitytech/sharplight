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
//   BL_COUNT=1   prints barrier and dispatch counts at vkDestroyDevice or process exit (barriers between two dispatches apart); with
//                BL_MODULES=1 also the dispatches per shader module (fnv1a-64 of the SPIR-V as in BL_DUMP) and its entry point (#2462)
//   BL_STATS=1   enables VK_KHR_pipeline_executable_properties and prints the driver's statistics of every compute pipeline (registers,
//                shared / local memory, instructions on NVIDIA) with its module hash and entry point (#2462)
//   BL_MEM=1     prints every vkAllocateMemory (size, memory type, its property flags and heap; #2483) and with BL_MEM=2 also every
//                vkBindBufferMemory (buffer size and usage, the memory's offset)
//   BL_SKIP=h,.. drops every dispatch of the pipelines built from these modules (wrong results): with BL_MODE=3 the busy time that
//                goes away is that kernel's share of the barrier-free GPU time (#2462)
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
// Shader module -> SPIR-V hash, pipeline -> hash, dispatches per hash (BL_MODULES / BL_SKIP, #2462).
#define BL_MAXOBJ 4096
static struct { uint64_t h; unsigned long long hash; char entry[64]; } bl_mods[BL_MAXOBJ]; static int bl_nmods;
static struct { uint64_t h; unsigned long long hash; char entry[64]; } bl_pipes[BL_MAXOBJ]; static int bl_npipes;
static struct { unsigned long long hash; char entry[64]; long n; } bl_disp[BL_MAXOBJ]; static int bl_ndisp;
static unsigned long long bl_skip[64]; static int bl_nskip = -1;
static unsigned long long bl_cur_hash; static char bl_cur_entry[64];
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
            if (r == VK_SUCCESS && bl_nmods < BL_MAXOBJ) { bl_mods[bl_nmods].h = (uint64_t)*sm; bl_mods[bl_nmods++].hash = h; }
            return r;
        }
    }
    VkResult r = next_csm(dev, ci, a, sm);
    if (r == VK_SUCCESS && bl_nmods < BL_MAXOBJ) { bl_mods[bl_nmods].h = (uint64_t)*sm; bl_mods[bl_nmods++].hash = h; }
    return r;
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
    for (int k = 0; k < bl_ndisp; k++) { fprintf(stderr, "[modules] %016llx %-16s %ld dispatches\n", bl_disp[k].hash, bl_disp[k].entry, bl_disp[k].n); }
    bl_ndisp = 0;
    n_in = n_ordered = n_rewritten = n_dispatch = n_empty = 0;
}
__attribute__((destructor)) static void bl_at_exit(void) { bl_print_counts(); }

static PFN_vkCreateComputePipelines next_ccp; static PFN_vkCmdBindPipeline next_bind;
static int bl_stats = -1;
static PFN_vkGetPipelineExecutablePropertiesKHR next_gpep; static PFN_vkGetPipelineExecutableStatisticsKHR next_gpes;
static void bl_print_stats(VkDevice dev, VkPipeline p, unsigned long long hash, const char* entry)
{
    if (!next_gpep || !next_gpes) { return; }
    VkPipelineInfoKHR pi = { VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, NULL, p };
    uint32_t ne = 0; if (next_gpep(dev, &pi, &ne, NULL) != VK_SUCCESS || ne == 0) { return; }
    VkPipelineExecutableInfoKHR ei = { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, NULL, p, 0 };
    uint32_t ns = 0; if (next_gpes(dev, &ei, &ns, NULL) != VK_SUCCESS || ns == 0) { return; }
    VkPipelineExecutableStatisticKHR st[64]; if (ns > 64) { ns = 64; }
    for (uint32_t k = 0; k < ns; k++) { st[k].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR; st[k].pNext = NULL; }
    next_gpes(dev, &ei, &ns, st);
    fprintf(stderr, "[stats] %016llx %-16s", hash, entry);
    for (uint32_t k = 0; k < ns; k++) {
        switch (st[k].format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: fprintf(stderr, " | %s=%u", st[k].name, st[k].value.b32); break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: fprintf(stderr, " | %s=%lld", st[k].name, (long long)st[k].value.i64); break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: fprintf(stderr, " | %s=%llu", st[k].name, (unsigned long long)st[k].value.u64); break;
        default: fprintf(stderr, " | %s=%g", st[k].name, st[k].value.f64); break;
        }
    }
    fprintf(stderr, "\n");
}
static VKAPI_ATTR VkResult VKAPI_CALL bl_CreateComputePipelines(VkDevice dev, VkPipelineCache pc, uint32_t n, const VkComputePipelineCreateInfo* ci,
    const VkAllocationCallbacks* a, VkPipeline* p)
{
    if (bl_stats < 0) { bl_stats = getenv("BL_STATS") ? atoi(getenv("BL_STATS")) : 0; }
    VkComputePipelineCreateInfo local[64];
    if (bl_stats && n <= 64) {
        for (uint32_t i = 0; i < n; i++) { local[i] = ci[i]; local[i].flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR; }
        ci = local;
    }
    VkResult r = next_ccp(dev, pc, n, ci, a, p);
    for (uint32_t i = 0; i < n && r == VK_SUCCESS; i++) {
        unsigned long long hash = 0;
        for (int k = bl_nmods - 1; k >= 0; k--) { if (bl_mods[k].h == (uint64_t)ci[i].stage.module) { hash = bl_mods[k].hash; break; } }
        if (bl_npipes < BL_MAXOBJ) {
            bl_pipes[bl_npipes].h = (uint64_t)p[i]; bl_pipes[bl_npipes].hash = hash;
            snprintf(bl_pipes[bl_npipes].entry, 64, "%s", ci[i].stage.pName ? ci[i].stage.pName : "?"); bl_npipes++;
        }
        if (bl_stats) { bl_print_stats(dev, p[i], hash, ci[i].stage.pName ? ci[i].stage.pName : "?"); }
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL bl_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p)
{
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) {
        bl_cur_hash = 0; bl_cur_entry[0] = 0;
        for (int k = bl_npipes - 1; k >= 0; k--) { if (bl_pipes[k].h == (uint64_t)p) { bl_cur_hash = bl_pipes[k].hash; memcpy(bl_cur_entry, bl_pipes[k].entry, 64); break; } }
    }
    next_bind(cb, bp, p);
}
static int bl_skipped(void)
{
    if (bl_nskip < 0) {
        bl_nskip = 0; const char* s = getenv("BL_SKIP");
        while (s && *s && bl_nskip < 64) { char* e; unsigned long long v = strtoull(s, &e, 16); if (e == s) { break; } bl_skip[bl_nskip++] = v; s = *e ? e + 1 : e; }
    }
    for (int k = 0; k < bl_nskip; k++) { if (bl_skip[k] == bl_cur_hash) { return 1; } }
    return 0;
}

static PFN_vkCmdDispatch next_dispatch;
static VKAPI_ATTR void VKAPI_CALL bl_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z)
{
    static int force = -1; if (force < 0) { force = getenv("BL_FORCE") ? atoi(getenv("BL_FORCE")) : 0; }
    n_dispatch++;
    if (bl_skipped()) { return; }
    static int modules = -1; if (modules < 0) { modules = getenv("BL_MODULES") ? atoi(getenv("BL_MODULES")) : 0; }
    if (modules) {
        int k; for (k = 0; k < bl_ndisp && bl_disp[k].hash != bl_cur_hash; k++) {}
        if (k == bl_ndisp && bl_ndisp < BL_MAXOBJ) { bl_ndisp++; bl_disp[k].hash = bl_cur_hash; memcpy(bl_disp[k].entry, bl_cur_entry, 64); bl_disp[k].n = 0; }
        if (k < BL_MAXOBJ) { bl_disp[k].n++; }
    }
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

// Memory allocations (BL_MEM, #2483): which memory types an application takes for its buffers.
static PFN_vkAllocateMemory next_alloc; static PFN_vkBindBufferMemory next_bbm; static PFN_vkCreateBuffer next_cb;
static VkPhysicalDeviceMemoryProperties bl_memprops; static int bl_mem = -1;
static struct { VkBuffer b; VkDeviceSize size; VkBufferUsageFlags usage; } bl_bufs[BL_MAXOBJ]; static int bl_nbufs;
static struct { VkDeviceMemory m; uint32_t type; VkDeviceSize size; } bl_mems[BL_MAXOBJ]; static int bl_nmems;
static VKAPI_ATTR VkResult VKAPI_CALL bl_AllocateMemory(VkDevice dev, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks* a, VkDeviceMemory* m)
{
    VkResult r = next_alloc(dev, ai, a, m);
    if (bl_mem > 0 && r == VK_SUCCESS) {
        uint32_t t = ai->memoryTypeIndex; VkMemoryPropertyFlags f = t < bl_memprops.memoryTypeCount ? bl_memprops.memoryTypes[t].propertyFlags : 0;
        int dedicated = 0;
        for (const VkBaseInStructure* n = ai->pNext; n; n = n->pNext) { if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) { dedicated = 1; } }
        fprintf(stderr, "[mem] alloc %12llu bytes type %u flags 0x%x (%s%s%s%s) heap %u%s\n", (unsigned long long)ai->allocationSize, t, f,
            f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? "device " : "", f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ? "visible " : "",
            f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT ? "coherent " : "", f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? "cached" : "",
            t < bl_memprops.memoryTypeCount ? bl_memprops.memoryTypes[t].heapIndex : 0, dedicated ? " dedicated" : "");
        if (bl_nmems < BL_MAXOBJ) { bl_mems[bl_nmems].m = *m; bl_mems[bl_nmems].type = t; bl_mems[bl_nmems++].size = ai->allocationSize; }
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL bl_CreateBuffer(VkDevice dev, const VkBufferCreateInfo* ci, const VkAllocationCallbacks* a, VkBuffer* b)
{
    VkResult r = next_cb(dev, ci, a, b);
    if (bl_mem > 1 && r == VK_SUCCESS && bl_nbufs < BL_MAXOBJ) { bl_bufs[bl_nbufs].b = *b; bl_bufs[bl_nbufs].size = ci->size; bl_bufs[bl_nbufs++].usage = ci->usage; }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL bl_BindBufferMemory(VkDevice dev, VkBuffer b, VkDeviceMemory m, VkDeviceSize off)
{
    if (bl_mem > 1) {
        VkDeviceSize size = 0; VkBufferUsageFlags usage = 0; uint32_t type = ~0u; VkDeviceSize msize = 0;
        for (int i = bl_nbufs - 1; i >= 0; i--) { if (bl_bufs[i].b == b) { size = bl_bufs[i].size; usage = bl_bufs[i].usage; break; } }
        for (int i = bl_nmems - 1; i >= 0; i--) { if (bl_mems[i].m == m) { type = bl_mems[i].type; msize = bl_mems[i].size; break; } }
        fprintf(stderr, "[mem] bind buffer %12llu bytes usage 0x%x at %12llu of a %llu-byte memory of type %u\n", (unsigned long long)size, usage,
            (unsigned long long)off, (unsigned long long)msize, type);
    }
    return next_bbm(dev, b, m, off);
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
    VkDeviceCreateInfo dci = *ci; const char* exts[256];
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, NULL, VK_TRUE };
    if (getenv("BL_STATS") && atoi(getenv("BL_STATS")) > 0 && ci->enabledExtensionCount < 255) {
        int have = 0;
        for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) { exts[i] = ci->ppEnabledExtensionNames[i]; if (!strcmp(exts[i], VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) { have = 1; } }
        dci.enabledExtensionCount = ci->enabledExtensionCount;
        if (!have) { exts[dci.enabledExtensionCount++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME; }
        dci.ppEnabledExtensionNames = exts;
        pef.pNext = (void*)dci.pNext; dci.pNext = &pef;
        ci = &dci;
    }
    VkResult r = create(pd, ci, a, dev);
    if (bl_mem < 0) { bl_mem = getenv("BL_MEM") ? atoi(getenv("BL_MEM")) : 0; }
    if (r == VK_SUCCESS && bl_mem > 0) {
        PFN_vkGetPhysicalDeviceMemoryProperties gmp = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(VK_NULL_HANDLE, "vkGetPhysicalDeviceMemoryProperties");
        if (!gmp && next_gipa) { gmp = (PFN_vkGetPhysicalDeviceMemoryProperties)next_gipa(VK_NULL_HANDLE, "vkGetPhysicalDeviceMemoryProperties"); }
        if (gmp) { gmp(pd, &bl_memprops); }
        for (uint32_t i = 0; i < bl_memprops.memoryTypeCount; i++) {
            fprintf(stderr, "[mem] type %u flags 0x%x heap %u (%llu bytes)\n", i, bl_memprops.memoryTypes[i].propertyFlags, bl_memprops.memoryTypes[i].heapIndex,
                (unsigned long long)bl_memprops.memoryHeaps[bl_memprops.memoryTypes[i].heapIndex].size);
        }
    }
    if (r == VK_SUCCESS) {
        next_alloc = (PFN_vkAllocateMemory)next_gdpa(*dev, "vkAllocateMemory");
        next_bbm = (PFN_vkBindBufferMemory)next_gdpa(*dev, "vkBindBufferMemory");
        next_cb = (PFN_vkCreateBuffer)next_gdpa(*dev, "vkCreateBuffer");
        next_gpep = (PFN_vkGetPipelineExecutablePropertiesKHR)next_gdpa(*dev, "vkGetPipelineExecutablePropertiesKHR");
        next_gpes = (PFN_vkGetPipelineExecutableStatisticsKHR)next_gdpa(*dev, "vkGetPipelineExecutableStatisticsKHR");
        next_barrier = (PFN_vkCmdPipelineBarrier)next_gdpa(*dev, "vkCmdPipelineBarrier");
        next_destroy_device = (PFN_vkDestroyDevice)next_gdpa(*dev, "vkDestroyDevice");
        next_csm = (PFN_vkCreateShaderModule)next_gdpa(*dev, "vkCreateShaderModule");
        next_dispatch = (PFN_vkCmdDispatch)next_gdpa(*dev, "vkCmdDispatch");
        next_ccp = (PFN_vkCreateComputePipelines)next_gdpa(*dev, "vkCreateComputePipelines");
        next_bind = (PFN_vkCmdBindPipeline)next_gdpa(*dev, "vkCmdBindPipeline");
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
    if (!strcmp(name, "vkAllocateMemory")) { return (PFN_vkVoidFunction)bl_AllocateMemory; }
    if (!strcmp(name, "vkBindBufferMemory")) { return (PFN_vkVoidFunction)bl_BindBufferMemory; }
    if (!strcmp(name, "vkCreateBuffer")) { return (PFN_vkVoidFunction)bl_CreateBuffer; }
    if (!strcmp(name, "vkDestroyDevice")) { return (PFN_vkVoidFunction)bl_DestroyDevice; }
    if (!strcmp(name, "vkCreateShaderModule")) { return (PFN_vkVoidFunction)bl_CreateShaderModule; }
    if (!strcmp(name, "vkCmdDispatch")) { return (PFN_vkVoidFunction)bl_CmdDispatch; }
    if (!strcmp(name, "vkCreateComputePipelines")) { return (PFN_vkVoidFunction)bl_CreateComputePipelines; }
    if (!strcmp(name, "vkCmdBindPipeline")) { return (PFN_vkVoidFunction)bl_CmdBindPipeline; }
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
    if (!strcmp(name, "vkAllocateMemory")) { return (PFN_vkVoidFunction)bl_AllocateMemory; }
    if (!strcmp(name, "vkBindBufferMemory")) { return (PFN_vkVoidFunction)bl_BindBufferMemory; }
    if (!strcmp(name, "vkCreateBuffer")) { return (PFN_vkVoidFunction)bl_CreateBuffer; }
    if (!strcmp(name, "vkDestroyDevice")) { return (PFN_vkVoidFunction)bl_DestroyDevice; }
    if (!strcmp(name, "vkCreateShaderModule")) { return (PFN_vkVoidFunction)bl_CreateShaderModule; }
    if (!strcmp(name, "vkCmdDispatch")) { return (PFN_vkVoidFunction)bl_CmdDispatch; }
    if (!strcmp(name, "vkCreateComputePipelines")) { return (PFN_vkVoidFunction)bl_CreateComputePipelines; }
    if (!strcmp(name, "vkCmdBindPipeline")) { return (PFN_vkVoidFunction)bl_CmdBindPipeline; }
    if (!strcmp(name, "vkBeginCommandBuffer")) { return (PFN_vkVoidFunction)bl_BeginCommandBuffer; }
    if (!strcmp(name, "vkEndCommandBuffer")) { return (PFN_vkVoidFunction)bl_EndCommandBuffer; }
    if (!strcmp(name, "vkQueueSubmit")) { return (PFN_vkVoidFunction)bl_QueueSubmit; }
    return next_gipa(inst, name);
}
