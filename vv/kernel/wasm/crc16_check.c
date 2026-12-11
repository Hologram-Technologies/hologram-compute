// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The crc16 unit's boundary test for the Wasm kernel, built into the kernel
 * (that port cannot load modules) and run once at boot. It calls crc16(), the
 * one function <linux/crc16.h> declares on this kernel line, and prints every
 * answer: the same lines as vv/kernel/arm64/crc16_check.c without the table,
 * which this line no longer exports. The kernel whose crc16 is upstream's and
 * the kernel whose crc16 is built from the unit's model print these lines; the
 * two printouts must be the same bytes. Nothing here knows the right answers.
 *
 * Then it times crc16 over 64 bytes, 4 KiB and 1 MiB (the 1 MiB as 256
 * chained calls over the same 4 KiB, since this kernel has no large
 * contiguous allocation to spare), with the host's clock through ktime.
 */
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/ktime.h>
#include <linux/printk.h>
#include <linux/slab.h>
#include <linux/types.h>
#include <linux/crc16.h>

#define SPAN 4096

static u16 crc16_check_sink;

static void __init crc16_check_speed(const u8 *bytes, const char *name, size_t length, int calls,
				     int rounds)
{
	u64 began, took;
	u16 value = 0;
	int round, call;

	began = ktime_get_ns();
	for (round = 0; round < rounds; round++)
		for (call = 0; call < calls; call++)
			value = crc16(value, bytes, length);
	took = ktime_get_ns() - began;
	crc16_check_sink ^= value;
	pr_info("CRC16-SPEED %s bytes %llu ns %llu answer %u\n", name,
		(unsigned long long)length * calls * rounds, (unsigned long long)took, value);
}

static int __init crc16_check_init(void)
{
	static const u8 nine[] = "123456789";
	u32 state = 0x2545f491;
	u8 *bytes;
	int at, length, row;

	bytes = kmalloc(SPAN, GFP_KERNEL);
	if (!bytes)
		return -ENOMEM;
	/* A fixed sequence of bytes, the same on every machine. */
	for (at = 0; at < SPAN; at++) {
		state = state * 1103515245u + 12345u;
		bytes[at] = state >> 24;
	}
	pr_info("CRC16-CHECK nine 0000 %u\n", crc16(0, nine, 9));
	pr_info("CRC16-CHECK nine ffff %u\n", crc16(0xffff, nine, 9));
	pr_info("CRC16-CHECK none 0000 %u\n", crc16(0, nine, 0));
	/* Every length to 64, then every 61st to the whole span, each from its own start value. */
	for (length = 0; length <= SPAN; length += length < 64 ? 1 : 61) {
		u16 start = (u16)((u32)length * 2654435761u >> 16);

		pr_info("CRC16-CHECK span %d %04x %u\n", length, start, crc16(start, bytes, length));
	}
	/* Every start value's step over one byte, folded eight to a line. */
	for (row = 0; row < 8192; row++) {
		u32 folded = 0;
		int column;

		for (column = 0; column < 8; column++) {
			u16 start = (u16)(row * 8 + column);

			folded = folded * 31 + crc16(start, &bytes[start & (SPAN - 1)], 1);
		}
		if ((row & 255) == 255)
			pr_info("CRC16-CHECK steps %d %08x\n", row, folded);
	}
	pr_info("CRC16-CHECK done\n");

	crc16_check_speed(bytes, "64B", 64, 1, 16384);
	crc16_check_speed(bytes, "4KiB", SPAN, 1, 256);
	crc16_check_speed(bytes, "1MiB", SPAN, 256, 4);
	pr_info("CRC16-SPEED done\n");
	kfree(bytes);
	return 0;
}
late_initcall(crc16_check_init);
