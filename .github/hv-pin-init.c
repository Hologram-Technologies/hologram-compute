/* Static guest init for the desktop pin, whose initrd carries only /init and /m. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static void say(const char *s) {
    if (write(1, s, strlen(s)) < 0) {
        return;
    }
    if (write(1, "\n", 1) < 0) {
        return;
    }
}

int main(void) {
    mount("proc", "/proc", "proc", 0, 0);
    mount("sysfs", "/sys", "sysfs", 0, 0);
    mount("devtmpfs", "/dev", "devtmpfs", 0, 0);
    FILE *order = fopen("/m/order", "r");
    char name[256];
    int loaded = 0;
    while (order && fgets(name, sizeof name, order)) {
        name[strcspn(name, "\n")] = 0;
        if (!name[0]) {
            continue;
        }
        char path[300];
        snprintf(path, sizeof path, "/m/%s", name);
        int fd = open(path, O_RDONLY);
        if (fd >= 0) {
            if (syscall(SYS_finit_module, fd, "", 0) == 0) {
                loaded++;
            }
            close(fd);
        }
    }
    if (order) {
        fclose(order);
    }
    char line[80];
    snprintf(line, sizeof line, "HV-MODULES %d", loaded);
    say(line);
    for (int i = 0; i < 50 && access("/dev/vda", F_OK) != 0; i++) {
        usleep(100000);
    }
    if (access("/dev/vda", F_OK) != 0) {
        say("HV-NOVDA");
        say("HV-MOUNT-FAIL");
    } else {
        mkdir("/newroot", 0755);
        if (mount("/dev/vda", "/newroot", "ext4", 0, 0) != 0) {
            snprintf(line, sizeof line, "HV-MOUNT-ERR %d", errno);
            say(line);
            say("HV-MOUNT-FAIL");
        } else {
            say("HV-MOUNTED");
        }
    }
    for (;;) {
        pause();
    }
}
