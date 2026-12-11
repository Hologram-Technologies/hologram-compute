// SPDX-License-Identifier: MIT OR GPL-2.0
/*
 * The kernel's side of the crc16 unit's boundary: it gives the unit its name
 * and exports what <linux/crc16.h> declares. The function is the object built
 * from boundary.rs and the model LexLean projected; the table is computed from
 * that same model when the unit is built (table.rs). Nothing here computes.
 */
#include <linux/module.h>
#include <linux/types.h>
#include <linux/crc16.h>

#include "crc16_table.h"
EXPORT_SYMBOL(crc16_table);

EXPORT_SYMBOL(crc16);

MODULE_DESCRIPTION("CRC16 calculations, from the unit's LexLean model");
MODULE_LICENSE("Dual MIT/GPL");
