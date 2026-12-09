// Kernel throughput of one SPIR-V compute module, outside any engine (#2483): N dispatches back to back without barriers in one command
// buffer, each over its own copy of the weights (so they come from DRAM, not L2), timed with timestamps around the whole chain. Runs a
// module as the Vulkan provider builds it (Slang SPIR-V, buffer device addresses in push constants) or as wgpu-native builds it (naga
// SPIR-V, storage buffers at bindings 0..n-1 of set 0, the parameters as push constants) — dump both with the layer's BL_DUMP.
//
//   kbench <wg|vk> <module.spv> <entry> <workgroups> <pc layout> [launches] [weight copies] [barrier]
//
// <pc layout> describes the parameter words; the buffers are: slot 0 = activations (x at byte 0, y at byte 65536), slots 1.. = weights.
//   comma-separated items: "x" / "y" / "w1" / "w2" ... (vk: 8-byte address; wg: two words, slot and byte offset) or a number (one 32-bit word)
//   e.g. Vulkan dual matvec: x,w1,w2,y,1     wgpu dual matvec: x,w1,w2,y,1   (the same order; wgpu's offsets are from its window)
// KB_ALT=1 switches between two pipelines of the module at every launch. Weight bytes per slot: KB_WEIGHT_BYTES (default 940032, a [576 -> 1536] q8_0r matrix). barrier=1 puts a compute barrier between launches.
// Prints the median of 15 repetitions: microseconds per launch and the weight bandwidth.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)

static int cmpd(const void* a, const void* b) { double d = *(const double*)a - *(const double*)b; return d < 0 ? -1 : d > 0; }

static uint32_t memtype(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want)
{
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want && mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size > (1ull << 30)) { return i; }
    }
    fprintf(stderr, "no memory type\n"); exit(1);
}

int main(int argc, char** argv)
{
    if (argc < 6) { fprintf(stderr, "usage: kbench <wg|vk> <module.spv> <entry> <workgroups> <pc layout> [launches] [weight copies] [barrier]\n"); return 2; }
    int vk = !strcmp(argv[1], "vk");
    const char* entry = argv[3];
    uint32_t groups = (uint32_t)atoi(argv[4]);
    int launches = argc > 6 ? atoi(argv[6]) : 200;
    int copies = argc > 7 ? atoi(argv[7]) : 100;
    int barrier = argc > 8 ? atoi(argv[8]) : 0;
    VkDeviceSize wbytes = getenv("KB_WEIGHT_BYTES") ? strtoull(getenv("KB_WEIGHT_BYTES"), 0, 10) : 940032;
    VkDeviceSize wstride = (wbytes + 255) / 256 * 256;

    // Parameter layout.
    char layout[512]; strncpy(layout, argv[5], sizeof layout - 1); layout[sizeof layout - 1] = 0;
    char* items[32]; int nitems = 0; int maxslot = 0;
    for (char* t = strtok(layout, ","); t && nitems < 32; t = strtok(NULL, ",")) { items[nitems++] = t; if (t[0] == 'w') { int s = atoi(t + 1); if (s > maxslot) { maxslot = s; } } }
    int slots = maxslot + 1;

    FILE* f = fopen(argv[2], "rb"); if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t* code = malloc(n); if (fread(code, 1, n, f) != (size_t)n) { return 1; } fclose(f);

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "kbench", 1, NULL, 0, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app };
    VkInstance inst; CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t npd = 8; VkPhysicalDevice pds[8]; CHECK(vkEnumeratePhysicalDevices(inst, &npd, pds));
    VkPhysicalDevice pd = pds[0];
    for (uint32_t i = 0; i < npd; i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p); if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = pds[i]; break; } }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    fprintf(stderr, "device: %s\n", props.deviceName);

    float prio = 1;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, 0, 1, &prio };
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    f12.bufferDeviceAddress = VK_TRUE; f12.shaderInt8 = VK_TRUE; f12.shaderFloat16 = VK_TRUE; f12.storageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12 };
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11 };
    f2.features.shaderInt64 = VK_TRUE; f2.features.shaderInt16 = VK_TRUE;
    // wgpu turns robustBufferAccess on; KB_ROBUST=0 leaves it off.
    f2.features.robustBufferAccess = getenv("KB_ROBUST") && !atoi(getenv("KB_ROBUST")) ? VK_FALSE : (vk ? VK_FALSE : VK_TRUE);
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci };
    VkDevice dev; CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    // Buffers: activations (1 MiB) and the weights of every slot in copies.
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkDeviceSize sizes[2] = { 1 << 20, wstride * (VkDeviceSize)copies * (VkDeviceSize)(slots - 1) + 256 };
    VkBuffer bufs[2]; VkDeviceMemory mems[2]; VkDeviceAddress addrs[2];
    for (int i = 0; i < 2; i++) {
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, sizes[i], usage };
        CHECK(vkCreateBuffer(dev, &bci, NULL, &bufs[i]));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, bufs[i], &mr);
        VkMemoryAllocateFlagsInfo afi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, memtype(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
        CHECK(vkAllocateMemory(dev, &mai, NULL, &mems[i]));
        CHECK(vkBindBufferMemory(dev, bufs[i], mems[i], 0));
        VkBufferDeviceAddressInfo bai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, bufs[i] };
        addrs[i] = vkGetBufferDeviceAddress(dev, &bai);
    }

    // Pipeline.
    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, (size_t)n, code };
    VkShaderModule sm; CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    uint32_t pcwords = 0;
    for (int i = 0; i < nitems; i++) { pcwords += (items[i][0] >= '0' && items[i][0] <= '9') ? 1 : 2; }
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pcwords * 4 };
    VkDescriptorSetLayoutBinding lb[16];
    for (int i = 0; i < slots; i++) { lb[i] = (VkDescriptorSetLayoutBinding){ (uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL }; }
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, vk ? 0 : (uint32_t)slots, lb };
    VkDescriptorSetLayout dsl; CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, vk ? 0 : 1, &dsl, 1, &pcr };
    VkPipelineLayout pl; CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, NULL }, pl };
    VkPipeline pipe; CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
    // KB_ALT=1: a second pipeline of the same module, bound alternately (every launch switches the pipeline, as in a model's step).
    int alt = getenv("KB_ALT") ? atoi(getenv("KB_ALT")) : 0;
    VkPipeline pipe2 = pipe; if (alt) { CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe2)); }

    // One descriptor set per weight copy (wgpu binds a bind group per dispatch): slot 0 the activations, slot k the k-th weight window.
    VkDescriptorSet* sets = calloc(copies, sizeof *sets);
    if (!vk) {
        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)(copies * slots) };
        VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, (uint32_t)copies, 1, &ps };
        VkDescriptorPool dp; CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
        for (int c = 0; c < copies; c++) {
            VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dsl };
            CHECK(vkAllocateDescriptorSets(dev, &dsai, &sets[c]));
            VkDescriptorBufferInfo bi[16]; VkWriteDescriptorSet w[16];
            for (int s = 0; s < slots; s++) {
                bi[s] = s == 0 ? (VkDescriptorBufferInfo){ bufs[0], 0, VK_WHOLE_SIZE }
                               : (VkDescriptorBufferInfo){ bufs[1], ((VkDeviceSize)c * (slots - 1) + (s - 1)) * wstride, wstride };
                w[s] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, sets[c], (uint32_t)s, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[s], NULL };
            }
            vkUpdateDescriptorSets(dev, (uint32_t)slots, w, 0, NULL);
        }
    }

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0 };
    VkCommandPool cp; CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb; CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2 };
    VkQueryPool qp; CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qp));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence; CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    // Fill: weights with 0x3c00 halves (scales 1.0, quants 0x00 / 0x3c), activations with 1.0f.
    {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdFillBuffer(cb, bufs[1], 0, VK_WHOLE_SIZE, 0x3c003c00u);
        vkCmdFillBuffer(cb, bufs[0], 0, VK_WHOLE_SIZE, 0x3f800000u);
        CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb };
        CHECK(vkQueueSubmit(q, 1, &si, fence)); CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull)); CHECK(vkResetFences(dev, 1, &fence));
    }

    double times[15];
    for (int rep = 0; rep < 15; rep++) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        CHECK(vkBeginCommandBuffer(cb, &bi));
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        for (int l = 0; l < launches; l++) {
            int c = l % copies;
            uint32_t pc[64]; uint32_t k = 0;
            for (int i = 0; i < nitems; i++) {
                const char* t = items[i];
                if (t[0] >= '0' && t[0] <= '9') { pc[k++] = (uint32_t)strtoul(t, 0, 0); continue; }
                int slot = t[0] == 'w' ? atoi(t + 1) : 0;
                VkDeviceSize off = t[0] == 'y' ? 65536 : 0;
                if (vk) {
                    VkDeviceAddress a = slot == 0 ? addrs[0] + off : addrs[1] + ((VkDeviceSize)c * (slots - 1) + (slot - 1)) * wstride;
                    pc[k++] = (uint32_t)a; pc[k++] = (uint32_t)(a >> 32);
                } else {
                    pc[k++] = (uint32_t)slot; pc[k++] = (uint32_t)off;
                }
            }
            if (alt) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (l & 1) ? pipe2 : pipe); }
            if (!vk) { vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[c], 0, NULL); }
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, k * 4, pc);
            if (barrier && l > 0) {
                VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            }
            vkCmdDispatch(cb, groups, 1, 1);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb };
        CHECK(vkQueueSubmit(q, 1, &si, fence)); CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull)); CHECK(vkResetFences(dev, 1, &fence));
        uint64_t ts[2]; CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        times[rep] = (double)(ts[1] - ts[0]) * props.limits.timestampPeriod / 1000.0 / launches;
        CHECK(vkResetCommandBuffer(cb, 0));
    }
    qsort(times, 15, sizeof times[0], cmpd);
    double us = times[7];
    printf("%s %s: %.3f us per launch (best %.3f), %.0f GB/s of weights\n", argv[1], argv[2], us, times[0], (double)wbytes * (slots - 1) / (us * 1000.0));
    return 0;
}
