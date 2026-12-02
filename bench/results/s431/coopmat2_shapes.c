#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const char* ct(VkComponentTypeKHR t){switch((int)t){case VK_COMPONENT_TYPE_FLOAT16_KHR:return "f16";case VK_COMPONENT_TYPE_FLOAT32_KHR:return "f32";
case VK_COMPONENT_TYPE_SINT8_KHR:return "s8";case VK_COMPONENT_TYPE_UINT8_KHR:return "u8";case VK_COMPONENT_TYPE_SINT32_KHR:return "s32";case VK_COMPONENT_TYPE_UINT32_KHR:return "u32";
case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT:return "e4m3";case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT:return "e5m2";case VK_COMPONENT_TYPE_BFLOAT16_KHR:return "bf16";default:{static char b[32];sprintf(b,"%d",t);return b;}}}
int main(){VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_3;
VkInstanceCreateInfo ci={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&ai;VkInstance in;if(vkCreateInstance(&ci,0,&in))return 1;
uint32_t n=8;VkPhysicalDevice pd[8];vkEnumeratePhysicalDevices(in,&n,pd);
PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV fx=(void*)vkGetInstanceProcAddr(in,"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV");
PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR kx=(void*)vkGetInstanceProcAddr(in,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
for(uint32_t d=0;d<n;d++){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(pd[d],&p);if(p.vendorID!=0x10de)continue;printf("%s driver %u.%u\n",p.deviceName,p.driverVersion>>22,(p.driverVersion>>14)&0xff);
uint32_t m=0;kx(pd[d],&m,0);VkCooperativeMatrixPropertiesKHR*k=calloc(m,sizeof*k);for(uint32_t i=0;i<m;i++)k[i].sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;kx(pd[d],&m,k);
for(uint32_t i=0;i<m;i++)printf(" KHR %ux%ux%u %s*%s+%s->%s scope=%d sat=%d\n",k[i].MSize,k[i].NSize,k[i].KSize,ct(k[i].AType),ct(k[i].BType),ct(k[i].CType),ct(k[i].ResultType),k[i].scope,k[i].saturatingAccumulation);
m=0;fx(pd[d],&m,0);VkCooperativeMatrixFlexibleDimensionsPropertiesNV*f=calloc(m,sizeof*f);for(uint32_t i=0;i<m;i++)f[i].sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV;fx(pd[d],&m,f);
for(uint32_t i=0;i<m;i++)printf(" NV2 gran %ux%ux%u %s*%s+%s->%s scope=%d wg=%u\n",f[i].MGranularity,f[i].NGranularity,f[i].KGranularity,ct(f[i].AType),ct(f[i].BType),ct(f[i].CType),ct(f[i].ResultType),f[i].scope,f[i].workgroupInvocations);}
return 0;}
