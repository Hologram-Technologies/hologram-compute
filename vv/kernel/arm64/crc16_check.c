// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The crc16 unit's boundary test, run inside the guest: it calls what
 * <linux/crc16.h> declares, crc16() and the exported crc16_table, through
 * whichever crc16 module the machine loaded, and prints every answer. The same
 * module is loaded on a machine whose crc16 is upstream's and on one whose
 * crc16 is built from the unit's model; the two printouts must be the same
 * bytes. Nothing here knows the right answers: they are compared, not checked.
 */
#include <linux/module.h>
#include <linux/types.h>
#include <linux/slab.h>
#include <linux/crc16.h>

#define SPAN 4096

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
	for (row = 0; row < 32; row++)
		pr_info("CRC16-CHECK table %02d %04x %04x %04x %04x %04x %04x %04x %04x\n", row,
			crc16_table[row * 8], crc16_table[row * 8 + 1], crc16_table[row * 8 + 2],
			crc16_table[row * 8 + 3], crc16_table[row * 8 + 4], crc16_table[row * 8 + 5],
			crc16_table[row * 8 + 6], crc16_table[row * 8 + 7]);
	kfree(bytes);
	pr_info("CRC16-CHECK done\n");
	return 0;
}

static void __exit crc16_check_exit(void)
{
}

module_init(crc16_check_init);
module_exit(crc16_check_exit);
MODULE_DESCRIPTION("The crc16 unit's boundary test: every answer printed, for comparison");
MODULE_LICENSE("Dual MIT/GPL");
