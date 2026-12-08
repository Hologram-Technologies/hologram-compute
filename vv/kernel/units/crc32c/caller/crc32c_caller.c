// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * A caller of the crc32c unit. On this kernel release nothing the machine
 * loads asks the crypto API for "crc32c" (ext4 and jbd2 call the kernel's
 * built-in crc32c() themselves), so a run that only boots never calls the
 * unit. This module asks for it, as a user in the kernel would, and prints
 * every answer; it judges none of them. A line is
 *
 *   CRC32C-DIGEST how key bytes digest
 *
 * how: the calls made (digest; parts: init, update, update, final; finup:
 * init, update, finup). key: the value the digest started from. bytes: what
 * was given, in hexadecimal, `-` for nothing. digest: what came back.
 */
#include <crypto/hash.h>
#include <linux/module.h>
#include <linux/string.h>
#include <linux/unaligned.h>

#define LONGEST 32

static void say(const char *how, u32 key, const u8 *bytes, unsigned int count, const u8 *out)
{
	if (count)
		pr_info("CRC32C-DIGEST %s %08x %*phN %08x\n", how, key, count, bytes, get_unaligned_le32(out));
	else
		pr_info("CRC32C-DIGEST %s %08x - %08x\n", how, key, get_unaligned_le32(out));
}

static int ask(struct crypto_shash *unit, u32 key, const u8 *bytes, unsigned int count)
{
	SHASH_DESC_ON_STACK(desc, unit);
	unsigned int half = count / 2;
	u8 out[4];
	int err;

	desc->tfm = unit;

	err = crypto_shash_digest(desc, bytes, count, out);
	if (err)
		return err;
	say("digest", key, bytes, count, out);

	err = crypto_shash_init(desc);
	if (!err)
		err = crypto_shash_update(desc, bytes, half);
	if (!err)
		err = crypto_shash_update(desc, bytes + half, count - half);
	if (!err)
		err = crypto_shash_final(desc, out);
	if (err)
		return err;
	say("parts", key, bytes, count, out);

	err = crypto_shash_init(desc);
	if (!err)
		err = crypto_shash_update(desc, bytes, half);
	if (!err)
		err = crypto_shash_finup(desc, bytes + half, count - half, out);
	if (err)
		return err;
	say("finup", key, bytes, count, out);
	return 0;
}

static int __init caller_load(void)
{
	static const u32 keys[] = { 0xffffffff, 0x04030201 };
	struct crypto_shash *unit;
	u8 bytes[LONGEST], raw[4];
	unsigned int k, i;
	int err = 0;

	unit = crypto_alloc_shash("crc32c", 0, 0);
	if (IS_ERR(unit))
		return PTR_ERR(unit);

	for (k = 0; k < ARRAY_SIZE(keys) && !err; k++) {
		put_unaligned_le32(keys[k], raw);
		err = crypto_shash_setkey(unit, raw, sizeof(raw));
		if (err)
			break;
		/* Nothing; the nine digits; then RFC 3720's four: zeros, ones, counting up, counting down. */
		err = ask(unit, keys[k], bytes, 0);
		if (!err)
			err = ask(unit, keys[k], (const u8 *)"123456789", 9);
		memset(bytes, 0x00, LONGEST);
		if (!err)
			err = ask(unit, keys[k], bytes, LONGEST);
		memset(bytes, 0xff, LONGEST);
		if (!err)
			err = ask(unit, keys[k], bytes, LONGEST);
		for (i = 0; i < LONGEST; i++)
			bytes[i] = i;
		if (!err)
			err = ask(unit, keys[k], bytes, LONGEST);
		for (i = 0; i < LONGEST; i++)
			bytes[i] = LONGEST - 1 - i;
		if (!err)
			err = ask(unit, keys[k], bytes, LONGEST);
	}
	crypto_free_shash(unit);
	if (!err)
		pr_info("CRC32C-CALLER asked\n");
	return err;
}

static void __exit caller_unload(void)
{
}

module_init(caller_load);
module_exit(caller_unload);

MODULE_DESCRIPTION("Asks the crypto API's crc32c for digests and prints them");
MODULE_LICENSE("Dual MIT/GPL");
