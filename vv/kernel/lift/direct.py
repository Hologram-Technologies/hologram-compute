#!/usr/bin/env python3
"""Direct recording: a kernel function's own compiled code, run on the host on generated inputs.

    direct.py TREE OUT SPECS...

For each function named in SPECS: the kernel build's saved compile of its source file is run
again for intermediate code (the same command the census uses); the function is taken out with
the functions of that file it calls and the constant data it reads; the same clang compiles it
for the host; a driver calls it a few thousand times on generated inputs and writes each call in
the recording format (see `FORMAT`).

What this is, and is not. It is the kernel's intermediate code for the function, compiled for
the host by the same compiler and run outside the kernel. It is not the kernel's machine code,
and nothing here ran in a kernel. The evidence is named "host differential against the kernel's
compiled function", a field of its own: never "lockstep", never "recorded in the kernel".

A function is not run, and says why, when what is left to link names anything outside it: a
function of the kernel proper it calls, or data that is not constant. Those wait for a recording
in the kernel.

Intermediate code, objects and drivers stay in OUT/work, inside the job. OUT/recorded holds what
may leave it: each call's registers, bytes and answer, names, counts.

SPECS, one function a block:

    NAME SOURCE RETURN ARGUMENT...
    NAME SOURCE             nothing more: what it returns and takes is read from its own first line
      with SOURCE...        other files whose functions may be included when NAME calls them
      tune C-STATEMENTS     run for each case after the inputs are filled, before the call

RETURN is void, u32, s32 or u64. An ARGUMENT is u32, u64 (a number) or mem:SIZE (a pointer to SIZE
bytes, filled; the bytes are recorded before and after). In `tune`: `c` is the case number,
`a[i]` argument i as the register holds it, `m0`, `m1`... the bytes of pointer argument 0, 1...,
`rnd()` the next number of the stated sequence, `bcase` whether this case was given boundary values,
`edge()` a value at or beside one of the code's boundaries, `CALLBACK` the address of a function of the
driver that records its three arguments and returns `cb_ret`.
"""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel  # noqa: E402

NL, TAB = chr(10), chr(9)
CASES = 4096
# The compiler's own helpers: a call to one of these is the compiler's, not the kernel's.
HELPERS = {"memcpy", "memset", "memmove", "memcmp"}

FORMAT = """Each line of a `.calls` file is one call, in the form of the kernel recordings: the function's address (here: in the
host program), rdi, rsi, rdx, an empty field, the value returned (cut to the width the function returns; 0 for a
function that returns nothing); then `e0`, the six argument registers, and for each pointer argument in order its
bytes before`>`after the call. A call that did not return has `trap:ill` (the BUG instruction), `trap:fpe`
(division by zero), `trap:unread` (a read of memory outside every window: past a window's end, or through a pointer
the call found in memory) or `trap:unwritten` (a write there) in place of the value; such a call adds the word
`fault:r|w:ADDRESS`, the address the call touched (hex), and is no claim either way: the original read or wrote what
no window recorded. A read outside every window is first answered where it can be: the page holding the address is
mapped, read-only, filled by the page generator below, and the call is run again from the same start (its windows
as they were); each page so given adds the word `read:PAGE` (hex), and a call that then returns is a claim like any
other. A page that cannot be mapped (address 0's page, the kernel's half, a window's guard page, memory in use)
leaves the call trap:unread. At most 8 pages a call. The page generator: byte k (0 to 4095) of the page at PAGE in
case C (the line's number in the file, from 0) is byte k%8 (lowest first) of splitmix64(PAGE + 8*(k/8)) XOR
splitmix64(C), where splitmix64(x) is: z = x + 0x9E3779B97F4A7C15; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
z = (z ^ (z >> 27)) * 0x94D049BB133111EB; z ^ (z >> 31), all modulo 2^64. `trap:segv` is left for a fault inside a window, which should not occur. A call made through a
pointer to the driver's stand-in adds one word: `call:` the callee's rdi,rsi,rdx `>` what it returned."""


def specs(path):
    found = []
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip()
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            words = line.split()
            if raw[0] in " " + TAB:
                if words[0] == "with":
                    found[-1]["with"] += words[1:]
                elif words[0] == "tune":
                    found[-1]["tune"].append(line.strip()[5:])
                else:
                    raise SystemExit("not understood: " + line)
                continue
            found.append({"name": words[0], "source": words[1], "returns": words[2] if len(words) > 2 else None, "arguments": words[3:], "with": [], "tune": []})
    return found


def tool(argv, text=None, cwd=None):
    done = subprocess.run(argv, input=text, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd)
    return done.returncode, done.stdout, done.stderr


def taken_out(text, names):
    """The named functions of a module with what they call in it and the constants they read."""
    argv = ["llvm-extract", "-S", "--recursive", "--keep-const-init", "-o", "-", "-"]
    for name in names:
        argv += ["--func", name]
    code, out, err = tool(argv, text)
    if code != 0:
        return None, err.strip().splitlines()[-1][:200] if err.strip() else "llvm-extract failed"
    return out, None


def for_host(text, targets):
    """The kernel's attributes, metadata and code model are dropped: on the host the function
    keeps its instructions and loses how the kernel wanted it called, traced and placed."""
    lines = []
    for raw in text.splitlines():
        if raw.startswith("attributes #") or raw.startswith("!") or raw.startswith("source_filename"):
            continue
        if raw.startswith("@llvm.used") or raw.startswith("@llvm.compiler.used"):
            continue  # the kernel's list of things to keep whether used or not
        if raw.strip().startswith("#dbg") or "@llvm.dbg." in raw:
            continue
        line = re.sub(r",? ![\w.]+ !\d+", "", raw)
        line = re.sub(r" #\d+", "", line)
        line = re.sub(r",? (section|partition) \"[^\"]*\"", "", line) if line.startswith(("define", "@")) else line
        if line.startswith("define") and any("@" + name + "(" in line for name in targets):
            line = re.sub(r"^define (internal |private |hidden |dso_local |noundef |protected )*", "define ", line)
        lines.append(line)
    # Everything the named functions do not reach is dropped: the file's other data and code
    # would otherwise come along and ask for the rest of the kernel.
    code, out, err = tool(["opt", "-S", "-passes=internalize,globaldce", "-internalize-public-api-list=" + ",".join(targets), "-o", "-", "-"], NL.join(lines) + NL)
    if code != 0:
        return None, "not valid once the kernel's attributes were dropped: " + first_error(err)
    return out, None


def first_error(said):
    lines = [line for line in said.splitlines() if "error" in line]
    return (lines or said.strip().splitlines() or ["?"])[0][:240]


def signature(text, name):
    """What a function returns and takes, read from its own first line, for a specification
    that gives only a name and a source: a pointer gets a window of 64 bytes (more where the
    compiler says more is always readable), a number its width. None if it is not that plain."""
    found = re.search(r"^define ([^@]*)@\"?" + re.escape(name) + r"\"?\((.*)\)[^)]*\{\s*$", text, re.M)
    if not found:
        return None
    kinds = re.findall(r"\b(void|ptr|i\d+|float|double|\[|\{|<|%)", found.group(1))
    if not kinds or kinds[-1] not in ("void", "ptr") and not re.fullmatch(r"i\d+", kinds[-1]):
        return None
    last = kinds[-1]
    returns = "void" if last == "void" else "u64" if last == "ptr" or int(last[1:]) > 32 else "u32"
    if last not in ("void", "ptr") and int(last[1:]) > 64:
        return None
    arguments, depth, piece = [], 0, ""
    for char in found.group(2) + ",":
        depth += char in "([{<"
        depth -= char in ")]}>"
        if char == "," and depth == 0:
            if piece.strip():
                arguments.append(piece.strip())
            piece = ""
        else:
            piece += char
    taken = []
    for argument in arguments:
        kind = argument.split()[0]
        if kind == "ptr" and "byval" not in argument and "sret" not in argument:
            sure = re.search(r"dereferenceable\((\d+)\)", argument)
            taken.append("mem:%d" % max(64, int(sure.group(1)) if sure else 0))
        elif re.fullmatch(r"i\d+", kind) and int(kind[1:]) <= 64:
            taken.append("u64" if int(kind[1:]) > 32 else "u32")
        else:
            return None
    return (returns, taken) if len(taken) <= 6 else None


def boundaries(text):
    """The numbers a function's own code compares against or cuts at: the constant of every
    comparison, every case of a switch, and the edges that a shift, a mask, a division or a
    remainder by a constant draws. Each with the width, in bytes, of the value it meets.
    Inputs are generated at, just below and just above each."""
    found = {}

    def add(value, bits):
        value &= (1 << 64) - 1 if bits > 32 else (1 << 32) - 1 if value < 0 or bits == 32 else (1 << 64) - 1
        found.setdefault(value, max(1, min(8, bits // 8)))

    number = r"(-?\d+)"
    for line in text.splitlines():
        line = line.strip()
        for bits, value in re.findall(r"\bicmp \w+ i(\d+) [^,]+, " + number + r"\b", line):
            add(int(value), int(bits))
        for bits, value in re.findall(r"\bicmp \w+ i(\d+) " + number + r",", line):
            add(int(value), int(bits))
        if line.startswith("switch ") or re.match(r"^i\d+ -?\d+, label", line):
            for bits, value in re.findall(r"\bi(\d+) " + number + r", label", line):
                add(int(value), int(bits))
        for bits, value in re.findall(r"\b(?:shl|lshr|ashr)(?: \w+)* i(\d+) [^,]+, (\d+)$", line):
            if int(value) < 63:
                add(1 << int(value), int(bits))
        for bits, value in re.findall(r"\b(?:and|udiv|sdiv|urem|srem)(?: \w+)* i(\d+) [^,]+, " + number + r"$", line):
            add(int(value), int(bits))
    return sorted(found.items())[:96]


def defined_in(text):
    return re.findall(r"^define [^@]*@\"?([\w.$]+)\"?\(", text, re.M)


def data_in(text):
    return re.findall(r"^@\"?([\w.$]+)\"? = (?!external)", text, re.M)


def undefined(obj):
    code, out, err = tool(["llvm-nm", "-u", obj])
    return sorted(set(line.split()[-1] for line in out.splitlines() if line.strip()))


DRIVER = r'''
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <signal.h>
#include <setjmp.h>
#include <sys/mman.h>
#include <ucontext.h>
typedef uint64_t u64;
extern void direct_target(void);
static u64 state = 0x123456789ABCDEF1ull;
static u64 rnd(void) { state = state * 6364136223846793005ull + 1442695040888963407ull; return (state >> 11) ^ (state << 53); }
/* Case 0 is all zeros, case 1 all ones, cases 2 to 65 one bit, the rest from the stated sequence. */
static u64 pick(u64 c) { return c == 0 ? 0 : c == 1 ? ~0ull : c <= 65 ? 1ull << (c - 2) : rnd(); }
static void fill(unsigned char *m, int n, u64 c) { for (int i = 0; i < n; i += 8) { u64 v = pick(c); for (int j = 0; j < 8 && i + j < n; j++) m[i + j] = v >> (8 * j); } }
/* A window ends where a page that may not be touched begins: a read or write past its end stops the call. */
static unsigned char *window(int n) {
  long page = 4096, whole = ((n + page - 1) / page) * page;
  unsigned char *at = mmap(0, whole + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  mprotect(at + whole, page, PROT_NONE);
  return at + whole - n;
}
static sigjmp_buf out; static volatile int why; static volatile u64 fault_at; static volatile int fault_write;
/* Every window's first byte and length: a fault outside all of them is memory no window recorded. */
static unsigned char *win_at[16]; static int win_len[16], wins;
static unsigned char *track(unsigned char *m, int n) { if (wins < 16) { win_at[wins] = m; win_len[wins++] = n; } return m; }
static int in_window(u64 a) { for (int i = 0; i < wins; i++) if (a - (u64)(uintptr_t)win_at[i] < (u64)win_len[i]) return 1; return 0; }
static void trapped(int s, siginfo_t *info, void *context) {
  why = s; fault_at = (u64)(uintptr_t)info->si_addr; fault_write = 0;
#ifdef REG_ERR
  /* x86-64: bit 1 of the page fault's error code says the access was a write. */
  fault_write = (((ucontext_t *)context)->uc_mcontext.gregs[REG_ERR] & 2) != 0;
#endif
  siglongjmp(out, 1);
}
static u64 cb_ret, cb_args[3]; static int cb_calls;
static u64 callback(u64 x, u64 y, u64 z) { cb_args[0] = x; cb_args[1] = y; cb_args[2] = z; cb_calls++; return cb_ret; }
#define CALLBACK ((u64)(uintptr_t)callback)
/* The numbers the function's own code compares against or cuts at, and the width each meets. */
static const u64 B[] = {@BOUNDS@ 0};
static const int BW[] = {@WIDTHS@ 1};
#define NB @NB@
static u64 edge(void) { u64 b = B[rnd() % (NB ? NB : 1)]; return b + rnd() % 3 - 1; }
static int close_to(u64 v) { for (int i = 0; i < NB; i++) if (v - B[i] + 1 <= 2) return 1; return 0; }
/* Pages given to a call that read outside its windows: see the format's page generator. */
static u64 smx(u64 x) { u64 z = x + 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static u64 given[8]; static int gave;
static int give(u64 page, u64 c) {
  if (gave == 8) return 0;
  void *at = mmap((void *)(uintptr_t)page, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  if (at == MAP_FAILED) return 0;
  if ((u64)(uintptr_t)at != page) { munmap(at, 4096); return 0; }
  u64 *w = at, k = smx(c);
  for (int i = 0; i < 512; i++) w[i] = smx(page + 8 * (u64)i) ^ k;
  mprotect(at, 4096, PROT_READ);
  given[gave++] = page; return 1;
}
static void hexed(FILE *f, const unsigned char *m, int n) { for (int i = 0; i < n; i++) fprintf(f, "%02x", m[i]); }
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "w");
  u64 (*fn)(u64, u64, u64, u64, u64, u64) = (u64 (*)(u64, u64, u64, u64, u64, u64))direct_target;
  struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = trapped; sa.sa_flags = SA_NODEFER | SA_SIGINFO;
  sigaction(SIGILL, &sa, 0); sigaction(SIGFPE, &sa, 0); sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0); sigaction(SIGTRAP, &sa, 0);
  long written = 0, traps = 0, through = 0, near = 0, unread = 0;
@WINDOWS@
  for (u64 c = 0; c < @CASES@; c++) {
    u64 a[6] = {0, 0, 0, 0, 0, 0}; u64 ret = 0;
    cb_ret = pick(c); cb_calls = 0;
@SETUP@
    /* One case in four, after the corner cases: values at, just below and just above a boundary. */
    int bcase = NB && c > 65 && c % 4 == 3;
    if (bcase) {
@BOUND@
    }
    { @TUNE@ }
    { int is = 0;
@NEAR@
      near += is; }
@BEFORE@
    why = 0;
    gave = 0;
    for (;;) {
      if (!sigsetjmp(out, 1)) { ret = fn(a[0], a[1], a[2], a[3], a[4], a[5]); break; }
      /* A read outside every window: give the page and run the call again from the same start. */
      if (!((why == SIGSEGV || why == SIGBUS) && !fault_write && !in_window(fault_at) && give(fault_at & ~4095ull, c))) break;
@RESTORE@
      why = 0; cb_calls = 0;
    }
    fprintf(f, "%llx %llx %llx %llx  ", (unsigned long long)(uintptr_t)direct_target, (unsigned long long)a[0], (unsigned long long)a[1], (unsigned long long)a[2]);
    int outside = (why == SIGSEGV || why == SIGBUS) && !in_window(fault_at);
    if (why) { fprintf(f, "trap:%s", why == SIGILL ? "ill" : why == SIGFPE ? "fpe" : why == SIGTRAP ? "trap" : !outside ? "segv" : fault_write ? "unwritten" : "unread"); traps++; unread += outside; }
    else fprintf(f, "%llx", (unsigned long long)(ret & @MASK@ull));
    fprintf(f, " e0 %llx,%llx,%llx,%llx,%llx,%llx", (unsigned long long)a[0], (unsigned long long)a[1], (unsigned long long)a[2], (unsigned long long)a[3], (unsigned long long)a[4], (unsigned long long)a[5]);
@AFTER@
    if (outside) fprintf(f, " fault:%c:%llx", fault_write ? 'w' : 'r', (unsigned long long)fault_at);
    for (int g = 0; g < gave; g++) { fprintf(f, " read:%llx", (unsigned long long)given[g]); munmap((void *)(uintptr_t)given[g], 4096); }
    if (cb_calls) { fprintf(f, " call:%llx,%llx,%llx>%llx", (unsigned long long)cb_args[0], (unsigned long long)cb_args[1], (unsigned long long)cb_args[2], (unsigned long long)cb_ret); through++; }
    fprintf(f, "\n"); written++;
  }
  fclose(f);
  printf("calls written: %ld; did not return: %ld (outside every window: %ld); through the pointer: %ld; near a boundary: %ld\n", written, traps, unread, through, near);
  return 0;
}
'''


def driver(spec, bounds=()):
    windows, setup, before, after, bound, near, restore = [], [], [], [], [], [], []
    numbers = []
    for at, kind in enumerate(spec["arguments"]):
        if kind.startswith("mem:"):
            size = int(kind[4:])
            windows.append("  unsigned char *m%d = track(window(%d), %d); unsigned char b%d[%d];" % (at, size, size, at, size))
            setup.append("    fill(m%d, %d, c); a[%d] = (u64)(uintptr_t)m%d;" % (at, size, at, at))
            before.append("    memcpy(b%d, m%d, %d);" % (at, at, size))
            restore.append("      memcpy(m%d, b%d, %d);" % (at, at, size))
            after.append("    fprintf(f, \" \"); hexed(f, b%d, %d); fprintf(f, \">\"); hexed(f, m%d, %d);" % (at, size, at, size))
            # A boundary value written somewhere in the window, at the width the code meets it.
            bound.append("      if (rnd() %% 2) { int k = rnd() %% (NB ? NB : 1); int w = BW[k] > %d ? %d : BW[k]; u64 v = B[k] + rnd() %% 3 - 1; memcpy(m%d + rnd() %% (%d - w + 1), &v, w); }" % (size, size, at, size))
        elif kind in ("u32", "u64"):
            cut = " & 0xffffffffull" if kind == "u32" else ""
            setup.append("    a[%d] = pick(c)%s;" % (at, cut))
            bound.append("      if (rnd() %% 4) a[%d] = edge()%s;" % (at, cut))
            # Two numbers are often compared with each other: one in eight is put beside its neighbour.
            if numbers:
                bound.append("      if (rnd() %% 8 == 0) a[%d] = (a[%d] + rnd() %% 3 - 1)%s;" % (at, numbers[-1], cut))
            numbers.append(at)
            near.append("      is |= close_to(a[%d]);" % at)
        else:
            raise SystemExit("argument not understood: " + kind)
    mask = {"void": "0", "u32": "0xffffffff", "s32": "0xffffffff", "u64": "0xffffffffffffffff"}[spec["returns"]]
    return (DRIVER.replace("@WINDOWS@", NL.join(windows)).replace("@SETUP@", NL.join(setup)).replace("@TUNE@", " ".join(spec["tune"]))
            .replace("@BOUND@", NL.join(bound)).replace("@NEAR@", NL.join(near))
            .replace("@BOUNDS@", "".join("%dull," % value for value, _ in bounds)).replace("@WIDTHS@", "".join("%d," % width for _, width in bounds))
            .replace("@NB@", str(len(bounds)))
            .replace("@BEFORE@", NL.join(before)).replace("@RESTORE@", NL.join(restore)).replace("@AFTER@", NL.join(after)).replace("@MASK@", mask).replace("@CASES@", str(CASES)))


def one(spec, sources, tree, work, out):
    """One function: a row that says what was linked, what was left out, and what was written."""
    name = spec["name"]
    row = {"symbol": name, "source": spec["source"], "ran": False, "included": [], "constants": [], "left": [], "why": ""}
    folder = os.path.join(work, name)
    os.makedirs(folder, exist_ok=True)

    def module_of(source):
        job = sources.get(os.path.normpath(source))
        if not job:
            return None, "no saved compile of " + source
        done = subprocess.run(kernel.as_text_command(job[3]), shell=True, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if done.returncode != 0:
            return None, source + " did not compile"
        return done.stdout.decode(errors="replace"), None

    text, problem = module_of(spec["source"])
    if problem:
        row["why"] = problem
        return row
    row["where"] = sources[os.path.normpath(spec["source"])][2]
    if name not in defined_in(text):
        row["why"] = "the compiler left no function of this name in " + spec["source"]
        return row
    part, problem = taken_out(text, [name])
    if problem:
        row["why"] = problem
        return row
    part, problem = for_host(part, [name])
    if problem:
        row["why"] = problem
        return row
    parts = [part]
    row["given"] = spec["returns"] is not None
    if spec["returns"] is None:
        read = signature(part, name)
        if not read:
            row["why"] = "its arguments are not plain numbers and pointers, six at most: it needs a written specification"
            return row
        spec = dict(spec, returns=read[0], arguments=read[1])
    row["shape"] = spec["returns"] + " (" + ", ".join(spec["arguments"]) + ")"
    row["included"] = [n for n in defined_in(parts[0]) if n != name]
    row["constants"] = data_in(parts[0])
    row["through_pointer"] = len(re.findall(r"\bcall [^@]*? %\d+\(", parts[0]))
    row["instructions_of_the_machine"] = len(re.findall(r"\basm\b", parts[0]))

    def compiled():
        objects = []
        for at, each in enumerate(parts):
            path = os.path.join(folder, "part%d.ll" % at)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(each)
            obj = os.path.join(folder, "part%d.o" % at)
            code, _, err = tool(["clang", "-O2", "-c", "-fno-pic", "-Wno-override-module", path, "-o", obj])
            if code != 0:
                return None, "did not compile for the host: " + first_error(err)
            objects.append(obj)
        whole = os.path.join(folder, "function.o")
        code, _, err = tool(["ld.lld", "-r", "-o", whole] + objects)
        if code != 0:
            return None, "the parts did not join: " + (err.strip().splitlines() or ["?"])[-1][:200]
        return whole, None

    whole, problem = compiled()
    if problem:
        row["why"] = problem
        return row
    missing = [n for n in undefined(whole) if n not in HELPERS]
    # A callee in another file the specification names is included, with what it calls there.
    for source in spec["with"]:
        if not missing:
            break
        other, problem = module_of(source)
        if problem:
            continue
        here = [n for n in missing if n in defined_in(other)]
        if not here:
            continue
        part, problem = taken_out(other, here)
        if problem:
            continue
        part, problem = for_host(part, here)
        if problem:
            continue
        parts.append(part)
        row["included"] += ["%s (%s)" % (n, source) for n in defined_in(parts[-1])]
        row["constants"] += data_in(parts[-1])
        whole, problem = compiled()
        if problem:
            row["why"] = problem
            return row
        missing = [n for n in undefined(whole) if n not in HELPERS]
    row["left"] = missing
    if missing:
        row["why"] = "calls or reads outside itself: " + ", ".join(missing[:6])
        return row
    # Only the function is seen by the driver, under one name; the rest keeps to itself.
    code, _, err = tool(["llvm-objcopy", "--redefine-sym", name + "=direct_target", whole])
    if code == 0:
        code, _, err = tool(["llvm-objcopy", "--keep-global-symbol", "direct_target", whole])
    if code != 0:
        row["why"] = "could not be named for the driver: " + err.strip()[:160]
        return row
    with open(os.path.join(folder, "driver.c"), "w", encoding="utf-8") as handle:
        bounds = boundaries(NL.join(parts))
        row["boundaries"] = len(bounds)
        handle.write(driver(spec, bounds))
    code, _, err = tool(["clang", "-O1", "-no-pie", "-fno-pic", "-w", "driver.c", "function.o", "-o", "driver"], cwd=folder)
    if code != 0:
        row["why"] = "the driver did not build: " + (err.strip().splitlines() or ["?"])[-1][:200]
        return row
    calls = os.path.join(out, name + ".calls")
    code, said, err = tool(["timeout", "300", os.path.join(folder, "driver"), calls])
    found = re.search(r"calls written: (\d+); did not return: (\d+); through the pointer: (\d+); near a boundary: (\d+)", said)
    if code != 0 or not found:
        row["why"] = "the driver stopped (%d): %s" % (code, (err or said).strip()[:160])
        return row
    row["written"], row["traps"], row["through"], row["near"] = (int(found.group(i)) for i in (1, 2, 3, 4))
    # Read back by position: every line must have the fields its specification gives it.
    windows = sum(1 for kind in spec["arguments"] if kind.startswith("mem:"))
    read = 0
    with open(calls, encoding="utf-8") as handle:
        for line in handle:
            words = line.rstrip(NL).split(" ")
            base = 8 + windows
            good = len(words) in (base, base + 1) and words[4] == "" and words[6] == "e0" and len(words[7].split(",")) == 6
            good = good and all(">" in word for word in words[8:base]) and (len(words) == base or words[base].startswith("call:"))
            read += 1 if good else 0
    row["read"] = read
    code, said, _ = tool(["llvm-nm", os.path.join(folder, "driver")])
    row["address"] = next((line.split()[0].lstrip("0") for line in said.splitlines() if line.endswith(" direct_target")), "?")
    row["ran"] = row["written"] == read == CASES
    if not row["ran"]:
        row["why"] = "counts differ: %d written, %d read, %d asked" % (row["written"], read, CASES)
    return row


def main(argv):
    tree, out, paths = argv[1], argv[2], argv[3:]
    work, recorded = os.path.join(out, "work"), os.path.join(out, "recorded")
    os.makedirs(work, exist_ok=True)
    os.makedirs(recorded, exist_ok=True)
    sources = {job[1]: job for job in kernel.survey_sources(tree)}
    rows = [one(spec, sources, tree, work, recorded) for path in paths for spec in specs(path)]
    with open(os.path.join(recorded, "symbols.tsv"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(TAB.join([row["symbol"], "host program", row.get("address", "not run"), "from " + row["source"]]) + NL)
    with open(os.path.join(recorded, "direct.json"), "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=1)
    print("### Host differential against the kernel's compiled function: the calls written" + NL)
    print("The kernel's intermediate code for each function, compiled for the host by the same compiler and called %d times on "
          "generated inputs. Not the kernel's machine code; nothing here ran in a kernel. This is not lockstep and not a recording in the kernel." % CASES + NL)
    print("| Function | From | In | Called as | Included with it | Constant data included | Left outside | Calls written | Lines read by position | Did not return | Through the pointer | Boundaries in its code | Calls with a number within one of a boundary | Verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    bad = False
    for row in rows:
        verdict = "written" if row["ran"] else "NOT RUN: " + row["why"]
        if row["ran"] and row.get("through_pointer"):
            verdict += "; calls through a pointer: the callee is the driver's stand-in, not kernel code"
        print("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row["symbol"], row["source"], row.get("where", "-"), row.get("shape", "-") + ("" if row.get("given", True) else ", read from the function's first line"), ", ".join("`%s`" % n for n in row["included"]) or "nothing",
            ", ".join("`%s`" % n for n in row["constants"]) or "none", ", ".join("`%s`" % n for n in row["left"]) or "nothing",
            row.get("written", "-"), row.get("read", "-"), row.get("traps", "-"), row.get("through", "-"), row.get("boundaries", "-"), row.get("near", "-"), verdict))
        bad = bad or (not row["ran"] and not row["left"])
    print(NL + FORMAT)
    print(NL + "A function with something left outside calls the kernel proper or reads data that is not constant: it is not run here and waits for a recording in the kernel.")
    # A function that could not be run for a reason other than what it calls is a fault of this step.
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv)
