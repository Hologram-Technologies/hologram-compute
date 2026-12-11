/* The lifter's own test functions. Written for this test; none is kernel code. Each has the
 * shape of something the lifter claims to say: fixed reads and writes, a table, a switch, loops
 * (one, nested, with an early exit), calls, a call through a pointer, a trap, stack memory,
 * signed and narrow arithmetic, the compiler's own copy and fill. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long s64;

struct pair { void *handler; u32 device; u32 pad; };

int t_compare(const struct pair *a, const struct pair *b)
{
	return (int)(a->device - b->device);
}

int t_final(const struct pair *d, u8 *out)
{
	u32 v = ~d->device;
	out[0] = v; out[1] = v >> 8; out[2] = v >> 16; out[3] = v >> 24;
	return 0;
}

static const struct { u32 build; u32 each; } t_times[8][2] = {
	{{0, 0}, {1, 1}}, {{150, 216}, {381, 119}}, {{170, 205}, {514, 112}}, {{177, 199}, {539, 110}},
	{{197, 194}, {644, 107}}, {{221, 192}, {735, 107}}, {{256, 189}, {881, 106}}, {{359, 188}, {1167, 109}},
};

u32 t_table(u64 whole, u64 part)
{
	u32 q = part >= whole ? 7 : (u32)(part * 8 / whole);
	u32 d = (u32)(whole >> 8);
	u32 one = t_times[q][0].build + t_times[q][0].each * d;
	u32 two = t_times[q][1].build + t_times[q][1].each * d;
	two += two >> 5;
	return two < one;
}

struct turner { u8 fill[20]; u8 state; u8 right; u8 left; };

void t_turn(struct turner *t)
{
	switch (t->state) {
	case 2: t->state = 3; t->left = 0; break;
	case 3: t->state = 2; t->right = 0; break;
	case 7: t->state = 0; break;
	default: break;
	}
}

static int t_digit(u8 c)
{
	if (c >= '0' && c <= '9') return c - '0';
	c |= 0x20;
	if (c >= 'a' && c <= 'f') return c - 'a' + 10;
	return -1;
}

int t_unhex(u8 *dst, const char *src, u64 count)
{
	while (count--) {
		int hi = t_digit(*src++);
		int lo = t_digit(*src++);
		if (hi < 0 || lo < 0) return -22;
		*dst++ = (hi << 4) | lo;
	}
	return 0;
}

static inline u32 rol32(u32 v, int s) { return (v << s) | (v >> (32 - s)); }

u32 t_hash(u32 salt, const u32 *data, u32 bytes)
{
	u32 x = 0, y = salt;
	const u32 *p = data;
	u32 n = bytes / 4;
	for (; n; n--) {
		u32 a = *p++;
		x ^= a; y ^= x; x = rol32(x, 7); x += y; y = rol32(y, 20); y *= 9;
	}
	return (y ^ (x * 0x61C88647u)) * 0x61C88647u;
}

static inline u64 rol64(u64 v, int s) { return (v << s) | (v >> (64 - s)); }

u64 t_mix(u64 a, u64 b, const u64 *key)
{
	u64 v0 = 0x736f6d6570736575ULL ^ key[0], v1 = 0x646f72616e646f6dULL ^ key[1];
	for (int i = 0; i < 3; i++) {
		v0 += v1; v1 = rol64(v1, 13); v1 ^= v0; v0 = rol64(v0, 32);
		v0 += b; v1 ^= a; a = rol64(a, 17) * 3;
	}
	return v0 ^ v1;
}

__attribute__((noinline)) u32 t_inner(u64 code)
{
	return code > (u64)-120;
}

u32 t_outer(u64 code)
{
	return t_inner(code) + t_inner(code + 1) * 2;
}

struct attribute { void *a; void *b; s64 (*show)(void *, struct attribute *, char *); };

s64 t_show(void *object, struct attribute *attr, char *buffer)
{
	s64 ret = -5;
	if (attr->show)
		ret = attr->show(object, attr, buffer);
	return ret;
}

int t_size(int bits, int level)
{
	if (bits < 0) bits = -bits;
	if (level < 1 || level > 8 || bits < 9 || bits > 15)
		__builtin_trap();
	return 5960 + (4 << bits) + (512 << level);
}

u32 t_grid(const u8 *cells, u32 rows, u32 columns)
{
	u32 total = 0;
	for (u32 r = 0; r < rows; r++) {
		u32 line = 0;
		for (u32 c = 0; c < columns; c++) {
			u8 v = cells[r * columns + c];
			if (v == 255) break;
			line += v;
		}
		total = total * 31 + line;
	}
	return total;
}

__attribute__((noinline)) void t_fill4(u32 *out, u32 seed)
{
	for (int i = 0; i < 4; i++) out[i] = seed * (i + 3) + i;
}

u32 t_stack(u32 seed, u32 pick)
{
	u32 local[4];
	t_fill4(local, seed);
	return local[pick & 3] ^ local[(pick >> 2) & 3];
}

s64 t_signed(int a, int b, signed char c, short d)
{
	s64 r = 0;
	if (b != 0 && !(a == (-2147483647 - 1) && b == -1)) {
		r += a / b;
		r += (s64)(a % b) << 8;
	}
	r ^= (s64)c * 1000003;
	r += (d >> 3);
	r += (a >> (b & 31));
	if (c < d) r = -r;
	return r;
}

u64 t_bits(u64 a, u32 b, u16 c)
{
	u64 r = __builtin_bswap64(a) ^ __builtin_bswap32(b);
	r += __builtin_popcountll(a);
	r += a ? __builtin_ctzll(a) : 99;
	r += b ? __builtin_clz(b) : 77;
	r ^= (u64)(u16)(c * 40503u) << 20;
	r += (u8)(a + b + c);
	r ^= a << (b & 63);
	r ^= a >> (c & 63);
	return r;
}

u64 t_wide(u64 a, u64 b)
{
	u64 hi = (u64)(((unsigned __int128)a * b) >> 64) & 0;
	return a * b + (a / (b | 1)) + (a % (b | 1)) + hi;
}

struct record { u8 head[8]; u8 body[24]; u32 length; };

u32 t_copy(struct record *to, const struct record *from, u32 length)
{
	__builtin_memcpy(to->body, from->body, sizeof to->body);
	__builtin_memset(to->head, 0x5a, sizeof to->head);
	if (length > 24) length = 24;
	__builtin_memset(to->body, 0, length);
	to->length = length;
	return to->body[23] + to->head[3];
}

int t_branch(int a, int b, int c)
{
	int r;
	if (a > b) {
		if (c & 1) r = a - c; else r = b + c;
	} else if (a == b) {
		r = c * 7;
	} else {
		r = (c < 0) ? -c : c >> 1;
	}
	if (r > 1000) r -= 1000;
	return r ^ a;
}

u32 t_scan(const u8 *bytes, u32 limit)
{
	u32 at = 0;
	while (at < limit && bytes[at] != 0)
		at++;
	return at;
}
