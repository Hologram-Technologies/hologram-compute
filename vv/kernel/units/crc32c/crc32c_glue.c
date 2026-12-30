// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The kernel's side of the crc32c unit's boundary. The unit is the kernel's
 * "crc32c" hash as the crypto API offers it; this file registers it and keeps
 * what the API asks a hash to keep: a key for each user and a running value
 * for each digest. Every value comes from the object built from boundary.rs
 * and the model LexLean projected. What this file does itself: it copies
 * values and reads and writes them as four bytes, low byte first.
 *
 * The kernel's own unit computes nothing either: it calls crc32c(), which is
 * built into the kernel. This one calls the model and not the kernel.
 *
 * The names the crypto API shows ("crc32c", "crc32c-lib") are the original
 * unit's, so that what asks for it by name finds this one.
 */
#include <crypto/internal/hash.h>
#include <linux/module.h>
#include <linux/unaligned.h>

u32 crc32c_unit_update(u32 value, const u8 *bytes, size_t count);
u32 crc32c_unit_digest(u32 value);
u32 crc32c_unit_start(void);

struct unit_key {
	u32 start;
};

struct unit_state {
	u32 value;
};

static int chksum_init(struct shash_desc *desc)
{
	struct unit_key *key = crypto_shash_ctx(desc->tfm);
	struct unit_state *state = shash_desc_ctx(desc);

	state->value = key->start;
	return 0;
}

static int chksum_setkey(struct crypto_shash *tfm, const u8 *bytes,
			 unsigned int count)
{
	struct unit_key *key = crypto_shash_ctx(tfm);

	if (count != sizeof(key->start))
		return -EINVAL;
	key->start = get_unaligned_le32(bytes);
	return 0;
}

static int chksum_update(struct shash_desc *desc, const u8 *bytes,
			 unsigned int count)
{
	struct unit_state *state = shash_desc_ctx(desc);

	state->value = crc32c_unit_update(state->value, bytes, count);
	return 0;
}

static int chksum_final(struct shash_desc *desc, u8 *out)
{
	struct unit_state *state = shash_desc_ctx(desc);

	put_unaligned_le32(crc32c_unit_digest(state->value), out);
	return 0;
}

static int chksum_finup(struct shash_desc *desc, const u8 *bytes,
			unsigned int count, u8 *out)
{
	struct unit_state *state = shash_desc_ctx(desc);

	put_unaligned_le32(crc32c_unit_digest(crc32c_unit_update(state->value, bytes, count)), out);
	return 0;
}

static int chksum_digest(struct shash_desc *desc, const u8 *bytes,
			 unsigned int count, u8 *out)
{
	struct unit_key *key = crypto_shash_ctx(desc->tfm);

	put_unaligned_le32(crc32c_unit_digest(crc32c_unit_update(key->start, bytes, count)), out);
	return 0;
}

static int chksum_user(struct crypto_tfm *tfm)
{
	struct unit_key *key = crypto_tfm_ctx(tfm);

	key->start = crc32c_unit_start();
	return 0;
}

static struct shash_alg unit = {
	.digestsize		= sizeof(u32),
	.setkey			= chksum_setkey,
	.init			= chksum_init,
	.update			= chksum_update,
	.final			= chksum_final,
	.finup			= chksum_finup,
	.digest			= chksum_digest,
	.descsize		= sizeof(struct unit_state),
	.base.cra_name		= "crc32c",
	.base.cra_driver_name	= "crc32c-lib",
	.base.cra_priority	= 100,
	.base.cra_flags		= CRYPTO_ALG_OPTIONAL_KEY,
	.base.cra_blocksize	= 1,
	.base.cra_ctxsize	= sizeof(struct unit_key),
	.base.cra_module	= THIS_MODULE,
	.base.cra_init		= chksum_user,
};

static int __init unit_load(void)
{
	return crypto_register_shash(&unit);
}

static void __exit unit_unload(void)
{
	crypto_unregister_shash(&unit);
}

module_init(unit_load);
module_exit(unit_unload);

MODULE_DESCRIPTION("CRC32c through the crypto API, from the unit's LexLean model");
MODULE_LICENSE("Dual MIT/GPL");
MODULE_ALIAS_CRYPTO("crc32c");
