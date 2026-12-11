// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * Asks whichever crc16 unit the machine has loaded for the checksum of the
 * nine digits and prints the answer. Loaded once for each question and then
 * unloaded, so it holds the unit only while it asks. It judges nothing.
 */
#include <linux/crc16.h>
#include <linux/module.h>

static int __init ask_load(void)
{
	static const u8 digits[9] = { '1', '2', '3', '4', '5', '6', '7', '8', '9' };

	pr_info("LIVE-ANSWER %04x\n", crc16(0, digits, sizeof(digits)));
	return 0;
}

static void __exit ask_unload(void)
{
}

module_init(ask_load);
module_exit(ask_unload);

MODULE_DESCRIPTION("Asks the loaded crc16 unit for the check value");
MODULE_LICENSE("Dual MIT/GPL");
