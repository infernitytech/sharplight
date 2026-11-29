// #318: counts where a command's L1 demand/prefetch fills come from (AMD Zen 4 PMC 0x44 LsAnyFillsFromSys, user mode,
// all threads): local L2, local CCX (own L3), near cache (another CCX's L2/L3), DRAM. perf is not installed; paranoid 2 is enough.
// build: cc -O2 -o fills fills.c   usage: ./fills <command> [args...]   (counts to stderr)
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
static const struct { const char *name; unsigned umask; } ev[] = {
    {"local_l2", 0x01}, {"local_ccx", 0x02}, {"near_cache", 0x04}, {"dram_io_near", 0x08}, {"far_cache", 0x10}};
int main(int argc, char **argv) {
    int go[2]; pipe(go);
    pid_t pid = fork();
    if (pid == 0) { char c; close(go[1]); read(go[0], &c, 1); execvp(argv[1], argv + 1); _exit(127); }
    int n = sizeof ev / sizeof ev[0], fd[8];
    for (int i = 0; i < n; i++) {
        struct perf_event_attr a; memset(&a, 0, sizeof a);
        a.size = sizeof a; a.type = PERF_TYPE_RAW; a.config = 0x44 | (ev[i].umask << 8);
        a.exclude_kernel = 1; a.exclude_hv = 1; a.inherit = 1; a.disabled = 1; a.enable_on_exec = 1;
        fd[i] = syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
        if (fd[i] < 0) perror("perf_event_open");
    }
    close(go[1]);
    int st; waitpid(pid, &st, 0);
    for (int i = 0; i < n; i++) { uint64_t v = 0; if (fd[i] >= 0) read(fd[i], &v, sizeof v); fprintf(stderr, "FILLS %s %llu\n", ev[i].name, (unsigned long long)v); }
    return WEXITSTATUS(st);
}
