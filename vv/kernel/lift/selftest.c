/* Functions written for the lane's own test: none is kernel code. Each exercises some of what
 * the lifter reads; the last ones are there to be refused, each for a cause this file names. */
#include <stdint.h>

static inline uint32_t turn(uint32_t x, int by) { return (x << by) | (x >> (32 - by)); }

/* Reads at two pointers, writes at one, returns a word: rotations, selections, sums. */
uint32_t stir(uint32_t state[4], const uint32_t input[4])
{
	uint32_t a = state[0], b = state[1], c = state[2], d = state[3];

	a = turn(a + ((b & c) | (~b & d)) + input[0] + 0x9E3779B9u, 5);
	d = turn(d + (a ^ b ^ c) + input[1], 11);
	c = turn(c + ((a & d) | (b & ~d)) + input[2], 17) - a;
	b = (b ^ (c >> 3)) + input[3];
	state[0] = a;
	state[1] = b;
	state[2] = c;
	state[3] = d;
	return b;
}

/* Branches that join, signed comparison, sign extension, an arithmetic shift, 64-bit sums. */
int64_t choose(int32_t x, int16_t y, uint64_t z)
{
	int64_t out;

	if (x < y)
		out = (int64_t)(x >> 3) + (int64_t)z;
	else if (z > 1000)
		out = (int64_t)(z - (uint64_t)(uint32_t)x);
	else
		out = -5;
	return out ^ (int64_t)y;
}

/* Sixteen bits and eight: narrowing and widening. */
uint16_t narrow(uint16_t value, uint8_t byte)
{
	value ^= byte;
	value = (uint16_t)((value >> 8) ^ (uint16_t)(value << 5) ^ (uint16_t)((value & 0xff) << 3));
	return (uint16_t)(value + 0x1021);
}

/* Shifts by an amount that is not known beforehand. */
uint64_t slide(uint64_t a, uint64_t b, unsigned by)
{
	return (((a + b) ^ (a - b)) >> (by & 63)) ^ (a << (by & 7));
}

/* A multiplication of 32-bit words. */
uint32_t scale(uint32_t a, uint32_t b)
{
	return (a ^ (b >> 5)) * 2654435761u + b;
}

struct record {
	uint8_t tag;
	uint32_t value;
	uint16_t small;
};

/* Fields of a structure at their own offsets. */
void bump(struct record *r, uint32_t by)
{
	r->value = r->value + by;
	r->small = (uint16_t)(r->small ^ r->tag);
}

/* The least and the greatest, signed and not. */
int32_t clamp(int32_t x, int32_t low, int32_t high, uint32_t cap)
{
	int32_t y = x < low ? low : x;

	y = y > high ? high : y;
	return (uint32_t)y > cap ? (int32_t)cap : y;
}

/* To be refused: a loop. */
uint32_t walk(const uint8_t *bytes, unsigned count)
{
	uint32_t sum = 0;

	while (count--)
		sum = (sum << 1) ^ *bytes++;
	return sum;
}

/* To be refused: division. */
uint32_t divide(uint32_t a, uint32_t b)
{
	return b ? a / b : 0;
}

extern uint32_t elsewhere(uint32_t);

/* To be refused: a call out. */
uint32_t asks(uint32_t a)
{
	return elsewhere(a) + 1;
}

static const uint16_t table[4] = { 1, 2, 3, 5 };

/* To be refused: a table. */
uint16_t looks(unsigned at)
{
	return table[at & 3];
}
