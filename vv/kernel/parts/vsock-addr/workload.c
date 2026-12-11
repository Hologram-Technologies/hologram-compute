// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The vsock-addr unit's workload: a program that opens vsock sockets, binds
 * them and asks for their names. Each of those is the kernel's own vsock code
 * calling the unit: to fill in a new socket's addresses, to check an address a
 * program hands in, to ask whether a socket is bound, and to compare the
 * address asked for with the ones already bound.
 *
 * It prints what it saw, and fails if any of it is not what the vsock(7)
 * manual page documents. It is written from that page and builds without the
 * kernel's headers: the address below is the one the page describes.
 */
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define FAMILY 40
#define ANY 0xffffffffu
#define TO_HOST 1

struct address {
	unsigned short family;
	unsigned short reserved;
	unsigned int port;
	unsigned int cid;
	unsigned char flags;
	unsigned char zero[3];
};

static int failures;

static void expect(const char *what, long got, long want)
{
	printf("UNIT-WORKLOAD %s: %ld%s\n", what, got, got == want ? "" : " WRONG");
	if (got != want)
		failures++;
}

/* 0, or the error the bind was refused with. */
static int bind_to(int s, unsigned short family, unsigned int port, unsigned char flags, socklen_t len)
{
	struct address a;

	memset(&a, 0, sizeof(a));
	a.family = family;
	a.port = port;
	a.cid = ANY;
	a.flags = flags;
	return bind(s, (struct sockaddr *)&a, len) == 0 ? 0 : errno;
}

static void name_of(int s, struct address *a)
{
	socklen_t len = sizeof(*a);

	memset(a, 0xee, sizeof(*a));
	if (getsockname(s, (struct sockaddr *)a, &len) != 0)
		a->family = 0xffff;
}

int main(void)
{
	struct address a;
	int one = socket(FAMILY, SOCK_STREAM, 0);
	int two = socket(FAMILY, SOCK_STREAM, 0);

	expect("two sockets open", one >= 0 && two >= 0, 1);
	name_of(one, &a);
	expect("a new socket's family", a.family, FAMILY);
	expect("a new socket's port is any", a.port, ANY);
	expect("a new socket's context id is any", a.cid, ANY);
	expect("a bind with another family is refused", bind_to(two, 2, 5000, 0, sizeof(a)), EINVAL);
	expect("a bind with an unknown flag is refused", bind_to(two, FAMILY, 5000, 2, sizeof(a)), EINVAL);
	expect("a bind with a short address is refused", bind_to(two, FAMILY, 5000, 0, 8), EINVAL);
	expect("a bind to port 5000", bind_to(one, FAMILY, 5000, 0, sizeof(a)), 0);
	name_of(one, &a);
	expect("the bound socket's family", a.family, FAMILY);
	expect("the bound socket's port", a.port, 5000);
	expect("a second bind of a bound socket is refused", bind_to(one, FAMILY, 5001, 0, sizeof(a)), EINVAL);
	expect("another socket's bind to port 5000 is refused", bind_to(two, FAMILY, 5000, 0, sizeof(a)), EADDRINUSE);
	expect("its bind to port 5002 with the to-host flag", bind_to(two, FAMILY, 5002, TO_HOST, sizeof(a)), 0);
	name_of(two, &a);
	expect("that socket's port", a.port, 5002);
	close(one);
	close(two);
	puts(failures ? "UNIT-WORKLOAD-FAILED" : "UNIT-WORKLOAD-PASSED");
	return failures != 0;
}
