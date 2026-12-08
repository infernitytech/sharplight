// #2435: samples the SoC's energy counters and the GPU's performance states through IOReport (no root needed, unlike powermetrics).
// build: clang -O2 -o gpu_power gpu_power.c -framework CoreFoundation -lIOReport
// usage: gpu_power [interval ms = 500] [--states]     (runs until killed; one line per interval on stdout)
// columns: uptime ms (the clock of Metal's GPUStartTime and of SHARPLIGHT_MTL_CB_LOG), GPU W, the other "Energy Model" channels an
// unprivileged process sees (no CPU energy on the M6), GPU active share (1 - OFF/IDLE residency), mean GPU frequency state index weighted by residency (or with
// --states the residency share of every state), thermal pressure level (com.apple.system.thermalpressurelevel: 0 nominal).
#include <CoreFoundation/CoreFoundation.h>
#include <notify.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
extern void IOReportMergeChannels(CFDictionaryRef a, CFDictionaryRef b, CFTypeRef c);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a, CFMutableDictionaryRef channels, CFMutableDictionaryRef *subscribed, uint64_t id, CFTypeRef b);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef subscription, CFMutableDictionaryRef subscribed, CFTypeRef a);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef previous, CFDictionaryRef current, CFTypeRef a);
extern CFStringRef IOReportChannelGetGroup(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel, int32_t index);
extern int32_t IOReportStateGetCount(CFDictionaryRef channel);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef channel, int32_t index);
extern int64_t IOReportStateGetResidency(CFDictionaryRef channel, int32_t index);

static void text(CFStringRef s, char *out, size_t n)
{
    out[0] = 0;
    if (s) CFStringGetCString(s, out, n, kCFStringEncodingUTF8);
}

static double joules(int64_t value, const char *unit)
{
    if (!strcmp(unit, "mJ")) return value / 1e3;
    if (!strcmp(unit, "uJ")) return value / 1e6;
    if (!strcmp(unit, "nJ")) return value / 1e9;
    return (double)value;
}

int main(int argc, char **argv)
{
    int interval = 500, states = 0;
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "--states")) states = 1;
        else interval = atoi(argv[i]);
    }

    CFDictionaryRef energy = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    CFDictionaryRef gpu = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), CFSTR("GPU Performance States"), 0, 0, 0);
    if (!energy || !gpu) { fprintf(stderr, "no IOReport channels\n"); return 1; }
    CFMutableDictionaryRef channels = CFDictionaryCreateMutableCopy(NULL, 0, energy);
    IOReportMergeChannels(channels, gpu, NULL);
    CFMutableDictionaryRef subscribed = NULL;
    IOReportSubscriptionRef subscription = IOReportCreateSubscription(NULL, channels, &subscribed, 0, NULL);
    if (!subscription) { fprintf(stderr, "no IOReport subscription\n"); return 1; }
    int token = 0;
    notify_register_check("com.apple.system.thermalpressurelevel", &token);

    CFDictionaryRef previous = IOReportCreateSamples(subscription, subscribed, NULL);
    uint64_t before = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (;;)
    {
        usleep(interval * 1000);
        CFDictionaryRef current = IOReportCreateSamples(subscription, subscribed, NULL);
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        double seconds = (now - before) / 1e9;
        CFDictionaryRef delta = IOReportCreateSamplesDelta(previous, current, NULL);
        CFArrayRef list = CFDictionaryGetValue(delta, CFSTR("IOReportChannels"));
        char line[4096]; int at = 0;
        double gpuW = 0; char other[1024]; int otherAt = 0; other[0] = 0;
        char gpuStates[2048]; gpuStates[0] = 0;
        for (CFIndex i = 0; list && i < CFArrayGetCount(list); i++)
        {
            CFDictionaryRef channel = CFArrayGetValueAtIndex(list, i);
            char group[64], name[128], unit[16];
            text(IOReportChannelGetGroup(channel), group, sizeof group);
            text(IOReportChannelGetChannelName(channel), name, sizeof name);
            if (!strcmp(group, "Energy Model"))
            {
                text(IOReportChannelGetUnitLabel(channel), unit, sizeof unit);
                double watts = joules(IOReportSimpleGetIntegerValue(channel, 0), unit) / seconds;
                if (!strcmp(name, "GPU Energy")) gpuW = watts;
                else if (watts > 0.005 && otherAt < 900)
                    otherAt += snprintf(other + otherAt, sizeof other - otherAt, " %s=%.2f", name, watts);
            }
            else if (!strcmp(name, "GPUPH"))
            {
                int32_t count = IOReportStateGetCount(channel);
                double total = 0, active = 0, weighted = 0; int sa = 0, index = 0;
                for (int32_t s = 0; s < count; s++) total += IOReportStateGetResidency(channel, s);
                for (int32_t s = 0; s < count; s++)
                {
                    char state[32];
                    text(IOReportStateGetNameForIndex(channel, s), state, sizeof state);
                    double r = IOReportStateGetResidency(channel, s);
                    if (!strcmp(state, "OFF") || !strcmp(state, "IDLE")) continue;
                    index++;
                    active += r; weighted += r * index;
                    if (states && total > 0) sa += snprintf(gpuStates + sa, sizeof gpuStates - sa, " %s=%.0f%%", state, 100 * r / total);
                }
                if (!states) snprintf(gpuStates, sizeof gpuStates, " state %.2f", active > 0 ? weighted / active : 0);
                at += snprintf(line + at, sizeof line - at, " active %.0f%%%s", total > 0 ? 100 * active / total : 0, gpuStates);
            }
        }
        uint64_t thermal = 0;
        notify_get_state(token, &thermal);
        printf("%.1f gpu %.2f%s |%s | thermal %llu\n", now / 1e6, gpuW, line, other, thermal);
        fflush(stdout);
        CFRelease(delta); CFRelease(previous);
        previous = current; before = now;
    }
}
