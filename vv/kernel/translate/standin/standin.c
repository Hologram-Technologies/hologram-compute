/* Stand-in functions for the translator's test. Written for this test; none is kernel code.
 * Each has a model of the same name's behaviour in src/Standin.lex.tex. In the test the six
 * are compiled under other names (NAME), beside the Rust translated from the models. */
#include <stdint.h>
#include <string.h>

#ifndef NAME
#define NAME(x) x
#endif

static uint16_t get16(const void *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t get32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t get64(const void *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static void put16(void *p, uint16_t v) { memcpy(p, &v, 2); }
static void put32(void *p, uint32_t v) { memcpy(p, &v, 4); }
static void put64(void *p, uint64_t v) { memcpy(p, &v, 8); }

#ifdef TRUSTED_BASE
/* The stand-in trusted base: two routines the translated code calls and does not contain. */
void standin_lock(uint8_t *lock) { put32(lock, 1); }
void standin_unlock(uint8_t *lock) { put32(lock, 0); }
#else
void standin_lock(uint8_t *lock);
void standin_unlock(uint8_t *lock);
#endif

/* 1. A number from a character: 0-9 and a-z, anything else all ones. */
uint32_t NAME(standin_digit)(uint8_t c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'z')
		return c - 'a' + 10;
	return 0xffffffffu;
}

/* 2. A hash over a buffer. */
uint32_t NAME(standin_fold)(const uint8_t *buffer, uint64_t count)
{
	uint32_t hash = 2166136261u;
	for (uint64_t i = 0; i < count; i++)
		hash = (hash ^ buffer[i]) * 16777619u;
	return hash;
}

/* 3. A counter at +4 with its limit at +8; a flag byte at +0 is set when the limit is reached. */
uint32_t NAME(standin_bump)(uint8_t *holder)
{
	uint32_t value = get32(holder + 4), limit = get32(holder + 8);
	if (value < limit) {
		put32(holder + 4, value + 1);
		return 0;
	}
	holder[0] = 1;
	return 1;
}

/* 4. Two words exchanged. The two may be the same word, or overlap. */
void NAME(standin_swap)(uint8_t *left, uint8_t *right)
{
	uint64_t one = get64(left), other = get64(right);
	put64(left, other);
	put64(right, one);
}

/* 5. A 16-bit word turned by three and mixed with a salt, in place; the old word is returned. */
uint16_t NAME(standin_mix16)(uint8_t *place, uint16_t salt)
{
	uint16_t old = get16(place);
	put16(place, (uint16_t)(((uint16_t)(old << 3) | (old >> 13)) ^ salt));
	return old;
}

/* 6. An addition between a lock and an unlock. */
uint32_t NAME(standin_guarded_add)(uint8_t *lock, uint8_t *place, uint32_t amount)
{
	uint32_t sum;
	standin_lock(lock);
	sum = get32(place) + amount;
	put32(place, sum);
	standin_unlock(lock);
	return sum;
}

/* 7. Bytes folded up to a zero byte or a count. */
uint32_t NAME(standin_scan)(const uint8_t *bytes, uint32_t count)
{
	uint32_t total = 0;
	for (uint32_t i = 0; i < count; i++) {
		if (!bytes[i])
			break;
		total = total * 31 + bytes[i];
	}
	return total;
}

/* 8. A run of bytes written, each made from the one before. More than forty-eight is a trap. */
uint16_t NAME(standin_spread)(uint8_t *bytes, uint32_t count, uint8_t seed)
{
	uint8_t value = seed;
	if (count > 48)
		__builtin_trap();
	for (uint32_t i = 0; i < count; i++) {
		bytes[i] = value;
		value = (uint8_t)(value * 5 + 1);
	}
	return (uint16_t)(value + count);
}

/* 9. One that calls the other two. */
uint32_t NAME(standin_both)(uint8_t *bytes, uint32_t count)
{
	uint16_t spread = NAME(standin_spread)(bytes, count & 31, 7);
	return NAME(standin_scan)(bytes, count) + spread;
}
