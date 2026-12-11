// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * How long 256 MiB takes through each of two units, whichever build of them
 * the machine has loaded: crc16() as <linux/crc16.h> declares it, and crc32c
 * as the crypto API offers it. The bytes are one mebibyte of a stated sequence
 * given 256 times, each call starting from the value the last one returned.
 * Each line says the bytes given, the nanoseconds the machine's own clock
 * counted, and the answer. This module judges nothing.
 */
#include <asm/cpufeature.h>
#include <crypto/hash.h>
#include <linux/crc16.h>
#include <linux/ktime.h>
#include <linux/module.h>
#include <linux/sched.h>
#include <linux/unaligned.h>
#include <linux/vmalloc.h>

#define PIECE (1u << 20)
#define PIECES 256

static int __init speed_load(void)
{
	struct crypto_shash *hash;
	u32 x = 0x9e3779b9;
	u8 out[4];
	u8 *bytes;
	u64 began, took;
	unsigned int i;
	u16 crc = 0;
	int err;

	bytes = vmalloc(PIECE);
	if (!bytes)
		return -ENOMEM;
	/* The sequence: xorshift (13, 17, 5) from 0x9e3779b9, the low byte of each value. */
	for (i = 0; i < PIECE; i++) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		bytes[i] = x;
	}
	/* What the kernel's built-in crc32c() may use on this processor. */
	pr_info("SPEED-MACHINE sse4_2 %d pclmulqdq %d\n",
		boot_cpu_has(X86_FEATURE_XMM4_2), boot_cpu_has(X86_FEATURE_PCLMULQDQ));

	began = ktime_get_ns();
	for (i = 0; i < PIECES; i++) {
		crc = crc16(crc, bytes, PIECE);
		cond_resched();
	}
	took = ktime_get_ns() - began;
	pr_info("SPEED crc16 %llu bytes %llu ns answer %04x\n", (u64)PIECE * PIECES, took, crc);

	hash = crypto_alloc_shash("crc32c", 0, 0);
	if (IS_ERR(hash)) {
		vfree(bytes);
		return PTR_ERR(hash);
	}
	{
		SHASH_DESC_ON_STACK(desc, hash);

		desc->tfm = hash;
		began = ktime_get_ns();
		err = crypto_shash_init(desc);
		for (i = 0; i < PIECES && !err; i++) {
			err = crypto_shash_update(desc, bytes, PIECE);
			cond_resched();
		}
		if (!err)
			err = crypto_shash_final(desc, out);
		took = ktime_get_ns() - began;
	}
	crypto_free_shash(hash);
	vfree(bytes);
	if (err)
		return err;
	pr_info("SPEED crc32c %llu bytes %llu ns answer %08x\n", (u64)PIECE * PIECES, took, get_unaligned_le32(out));
	pr_info("SPEED-DONE\n");
	return 0;
}

static void __exit speed_unload(void)
{
}

module_init(speed_load);
module_exit(speed_unload);

MODULE_DESCRIPTION("Times 256 MiB through crc16 and the crypto API's crc32c");
MODULE_LICENSE("Dual MIT/GPL");
