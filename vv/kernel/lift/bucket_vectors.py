"""`kappa bucket` against Hologram's own bucket encoder (pull request 300, si/kappa-pointer at
b1b88a08, shell/kappa-bucket.mjs): the version CIDs below were made by that code from the same
files, which this script makes again from a fixed generator (nothing kernel-derived). Cases: an
empty bucket; one empty object; a boot set's six keys with objects of 0 to 3 blocks and a parent;
700 keys, so the tree has two levels; keys whose UTF-8 order differs from UTF-16's.

    python3 bucket_vectors.py KAPPA_BIN
"""
import os
import subprocess
import sys
import tempfile

CASES = [
    ("empty", [], None, "bafyr4igmv7gkygeowsuhdsl7h43cjlil3oi27qkgnov3iuolgvf7alvwxy"),
    ("one", [("config", 0, 1)], None, "bafyr4ibicrc7odickrzybebi3sqyiupk7443o4tzohpqqv5lgp6r5vq3qm"),
    ("boot", [("image/vmlinuz", 262144 * 2 + 7, 2), ("config", 1000, 3), ("models/f.lex.tex", 262144, 4),
              ("rust/f.rs", 5, 5), ("certs/f.json", 1, 6), ("verdicts/x", 33, 7)],
     "bafyr4ibicrc7odickrzybebi3sqyiupk7443o4tzohpqqv5lgp6r5vq3qm", "bafyr4igqevg3s3v5nacbxfjpfeumqbxqogwsuidxelfjcfdjzf7yffqfkq"),
    ("many", [("verdicts/%04dé" % i, i % 50, 100 + i) for i in range(700)], None,
     "bafyr4ig7uqesij4kwu4iokk3jfxvz7irzny2e6zepcykjgrk4eti6n3stm"),
    ("utf8", [("a", 1, 8), ("é", 1, 9), ("￿", 1, 10), ("\U0001f600", 1, 11), ("B", 1, 12)], None,
     "bafyr4ifurswbmj6zvvj6t7fe42avp56qqcpfdrdrpnxjblbwhk5nake4ai"),
]


def bytes_of(n, seed):
    out, x = bytearray(n), seed
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
        out[i] = x >> 24
    return bytes(out)


def main(kappa):
    work, bad = tempfile.mkdtemp(), 0
    for name, files, parent, want in CASES:
        lines = []
        args = [kappa, "bucket", os.path.join(work, name, "blocks")] + (["parent=" + parent] if parent else [])
        for key, n, seed in files:
            path = os.path.join(work, name, "f%d" % seed)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(bytes_of(n, seed))
            lines.append("%s=%s" % (key, path))
        # The keys through @LIST, as a boot set of thousands of models would give them.
        listed = os.path.join(work, name + ".list")
        with open(listed, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")
        got = subprocess.run(args + ["@" + listed], stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
        if got.stdout.strip() != want:
            bad += 1
            print("bucket %s: kappa %s, Hologram %s %s" % (name, got.stdout.strip(), want, got.stderr.strip()[:200]))
    print("kappa bucket against Hologram PR 300: %d of %d agree" % (len(CASES) - bad, len(CASES)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
