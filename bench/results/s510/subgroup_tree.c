// benchmarks §283 (#510): which pairwise tree the driver gives subgroupAdd over 32 lanes (large +-x at lanes i, j, 1 at lane k: the sum is 0 when k joins i or j first).
// glslangValidator -V --target-env vulkan1.3 subgroup_tree.comp -o t.spv && gcc subgroup_tree.c -o t -lvulkan && ./t <device index> t.spv
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CK(x) do{VkResult r=(x);if(r){printf("err %d line %d\n",r,__LINE__);exit(1);}}while(0)
int main(int ac,char**av){int dev=atoi(av[1]);
 VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_3;
 VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&ai;VkInstance in;CK(vkCreateInstance(&ici,0,&in));
 uint32_t n=8;VkPhysicalDevice pd[8];vkEnumeratePhysicalDevices(in,&n,pd);VkPhysicalDevice p=pd[dev];
 VkPhysicalDeviceProperties pp;vkGetPhysicalDeviceProperties(p,&pp);printf("%s\n",pp.deviceName);
 VkQueueFamilyProperties qf[16];n=16;vkGetPhysicalDeviceQueueFamilyProperties(p,&n,qf);int q=0;while(!(qf[q].queueFlags&VK_QUEUE_COMPUTE_BIT))q++;
 float pr=1;VkDeviceQueueCreateInfo qi={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=q;qi.queueCount=1;qi.pQueuePriorities=&pr;
 VkPhysicalDeviceVulkan13Features f13={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};f13.subgroupSizeControl=1;f13.computeFullSubgroups=1;
 VkDeviceCreateInfo di={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.pNext=&f13;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;VkDevice d;CK(vkCreateDevice(p,&di,0,&d));VkQueue Q;vkGetDeviceQueue(d,q,0,&Q);
 // triples
 int T=32*31/2*30+1; VkDeviceSize sz=(VkDeviceSize)T*32*4;
 VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(p,&mp);VkBuffer b[2];float*m[2];
 for(int i=0;i<2;i++){VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=sz;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;CK(vkCreateBuffer(d,&bi,0,&b[i]));VkMemoryRequirements r;vkGetBufferMemoryRequirements(d,b[i],&r);int t=0;while(!((r.memoryTypeBits>>t)&1)||(mp.memoryTypes[t].propertyFlags&6)!=6)t++;
  VkMemoryAllocateInfo mi={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=r.size;mi.memoryTypeIndex=t;VkDeviceMemory mm;CK(vkAllocateMemory(d,&mi,0,&mm));vkBindBufferMemory(d,b[i],mm,0);CK(vkMapMemory(d,mm,0,sz,0,(void**)&m[i]));memset(m[i],0,sz);}
 int c=0;for(int i=0;i<32;i++)for(int j=i+1;j<32;j++)for(int k=0;k<32;k++)if(k!=i&&k!=j){float*x=m[0]+c*32;x[i]=1073741824.f;x[j]=-1073741824.f;x[k]=1;c++;}
 {float*x=m[0]+c*32;srand(1);for(int i=0;i<32;i++)x[i]=rand()/(float)RAND_MAX-.5f;c++;}
 VkDescriptorSetLayoutBinding lb[2]={{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0}};
 VkDescriptorSetLayoutCreateInfo li={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=2;li.pBindings=lb;VkDescriptorSetLayout L;CK(vkCreateDescriptorSetLayout(d,&li,0,&L));
 VkPipelineLayoutCreateInfo pli={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&L;VkPipelineLayout PL;CK(vkCreatePipelineLayout(d,&pli,0,&PL));
 VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2};VkDescriptorPoolCreateInfo dp={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ps;VkDescriptorPool P;CK(vkCreateDescriptorPool(d,&dp,0,&P));
 VkDescriptorSetAllocateInfo da={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=P;da.descriptorSetCount=1;da.pSetLayouts=&L;VkDescriptorSet S;CK(vkAllocateDescriptorSets(d,&da,&S));
 for(int i=0;i<2;i++){VkDescriptorBufferInfo bi={b[i],0,VK_WHOLE_SIZE};VkWriteDescriptorSet w={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.dstSet=S;w.dstBinding=i;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&bi;vkUpdateDescriptorSets(d,1,&w,0,0);}
 static char code[65536];FILE*f=fopen(av[2],"rb");size_t cs=fread(code,1,65536,f);VkShaderModuleCreateInfo si={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=cs;si.pCode=(void*)code;VkShaderModule M;CK(vkCreateShaderModule(d,&si,0,&M));
 VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};rs.requiredSubgroupSize=32;
 VkComputePipelineCreateInfo ci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;ci.stage.pNext=&rs;ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=M;ci.stage.pName="main";ci.layout=PL;VkPipeline pl;CK(vkCreateComputePipelines(d,0,1,&ci,0,&pl));
 VkCommandPoolCreateInfo cp={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cp.queueFamilyIndex=q;VkCommandPool C;CK(vkCreateCommandPool(d,&cp,0,&C));VkCommandBufferAllocateInfo ca={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=C;ca.commandBufferCount=1;VkCommandBuffer cb;CK(vkAllocateCommandBuffers(d,&ca,&cb));
 VkCommandBufferBeginInfo bg={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vkBeginCommandBuffer(cb,&bg);vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,PL,0,1,&S,0,0);vkCmdDispatch(cb,T,1,1);vkEndCommandBuffer(cb);
 VkSubmitInfo su={VK_STRUCTURE_TYPE_SUBMIT_INFO};su.commandBufferCount=1;su.pCommandBuffers=&cb;CK(vkQueueSubmit(Q,1,&su,0));CK(vkQueueWaitIdle(Q));
 int diff=0;for(int t=0;t<T;t++)for(int l=1;l<32;l++)diff+=m[1][t*32]!=m[1][t*32+l];
 printf("lane differences %d\n",diff);
 // for each pair: number of k absorbed before cancel == LCA cluster size-2
 c=0;static int cl[32][32];for(int i=0;i<32;i++)for(int j=i+1;j<32;j++)for(int k=0;k<32;k++)if(k!=i&&k!=j){cl[i][j]+=m[1][c*32]==0;c++;}
 for(int i=0;i<32;i++)for(int j=i+1;j<32;j++)cl[j][i]=cl[i][j];
 printf("absorbed-before-cancel counts (row i, col j):\n");for(int i=0;i<32;i++){for(int j=0;j<32;j++)printf("%3d",cl[i][j]);puts("");}
}
