/* Static guest init for the desktop pin, whose initrd carries only /init and /m. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static void say(const char *s) {
    write(1, s, strlen(s));
    write(1, "\n", 1);
}

int main(void) {
    mount("proc", "/proc", "proc", 0, 0);
    mount("sysfs", "/sys", "sysfs", 0, 0);
    mount("devtmpfs", "/dev", "devtmpfs", 0, 0);
    FILE *order = fopen("/m/order", "r");
    char name[256];
    while (order && fgets(name, sizeof name, order)) {
        name[strcspn(name, "\n")] = 0;
        if (!name[0]) {
            continue;
        }
        char path[300];
        snprintf(path, sizeof path, "/m/%s", name);
        int fd = open(path, O_RDONLY);
        if (fd >= 0) {
            syscall(SYS_finit_module, fd, "", 0);
            close(fd);
        }
    }
    if (order) {
        fclose(order);
    }
    for (int i = 0; i < 50 && access("/dev/vda", F_OK) != 0; i++) {
        usleep(100000);
    }
    mkdir("/newroot", 0755);
    if (mount("/dev/vda", "/newroot", "ext4", 0, 0) != 0) {
        say("HV-MOUNT-FAIL");
    } else {
        say("HV-MOUNTED");
    }
    for (;;) {
        pause();
    }
}
