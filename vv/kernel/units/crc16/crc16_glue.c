// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The kernel's side of the crc16 unit's boundary: it gives the unit its name
 * and exports its one function. The function itself is the object built from
 * boundary.rs and the model LexLean projected; nothing here computes.
 */
#include <linux/module.h>
#include <linux/types.h>
#include <linux/crc16.h>

EXPORT_SYMBOL(crc16);

MODULE_DESCRIPTION("CRC16 calculations, from the unit's LexLean model");
MODULE_LICENSE("Dual MIT/GPL");
