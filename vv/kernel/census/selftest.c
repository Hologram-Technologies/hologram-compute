/* Not kernel code: one small function for every class the census names, so the reader of the
 * compiler's intermediate code is tested against a known answer before it reads the kernel. */
#define KEEP __attribute__((noinline))

static const unsigned short table[8] = {3, 1, 4, 1, 5, 9, 2, 6};
int state;
extern int outside(int value);

KEEP int add(int a, int b) { return a * 31 + b; }
KEEP int looks_up(unsigned i) { return table[i & 7]; }
KEEP int calls_pure(int a) { return add(a, 3) + 1; }
KEEP int calls_closure(int a) { return calls_pure(a) ^ 5; }
KEEP int reads(const int *p) { return *p; }
KEEP void writes(int *p, int v) { *p = v; }
KEEP unsigned loops(unsigned n)
{
	unsigned x = 1;
#pragma clang loop unroll(disable)
	while (n--)
		x = x * 7 + (x >> 3);
	return x;
}
KEEP int global_read(void) { return state; }
KEEP void global_write(int v) { state = v; }
KEEP int indirect(int (*f)(int), int a) { return f(a) + 1; }
KEEP int atomic(int *p) { return __sync_fetch_and_add(p, 1); }
KEEP int assembly(int a) { __asm__ volatile("nop"); return a; }
KEEP int stack(unsigned i) { volatile int a[4]; a[i & 3] = 1; return a[(i + 1) & 3]; }
KEEP int calls_outside(int a) { return outside(a) + 1; }
KEEP int calls_stopped(const int *p) { return reads(p) + 1; }

struct pair { int a; int b; };
KEEP int field_sum(const struct pair *p) { return p->a + p->b; }
KEEP void swap_add(struct pair *p) { int a = p->a, b = p->b; p->a = b; p->b = a + b; }
KEEP int store_then_load(int *p, const int *q) { *p = 1; return *q; }
KEEP unsigned over_buffer(const unsigned char *bytes, unsigned long n)
{
	unsigned s = 0;
#pragma clang loop unroll(disable)
	while (n--)
		s = (s >> 3) ^ table[(s ^ *bytes++) & 7];
	return s;
}

struct holder { const int *inner; };
extern const int outside_constant;
KEEP int deref_twice(const struct holder *h) { return *h->inner; }
KEEP int reads_constant(void) { return outside_constant; }
KEEP int traps(int a) { if (a < 0) __asm__ volatile("ud2"); return a; }
KEEP unsigned fixed_loop(unsigned x)
{
#pragma clang loop unroll(disable)
	for (int i = 0; i < 1000; i++)
		x = x * 7 + (x >> 3);
	return x;
}
KEEP int at_index(const int *p, unsigned long i) { return p[i]; }
