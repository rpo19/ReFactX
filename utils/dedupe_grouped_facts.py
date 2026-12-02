"""Drop repeated facts from a subject-grouped fact dump (stdin -> stdout).

Facts of a subject are contiguous in the verbalized dumps, so a set per subject
is enough. Subjects are split at the first `` -> `` (arrow) or ``> <`` (angle).

    zcat in.txt.gz | python -m utils.dedupe_grouped_facts | gzip -1 > out.txt.gz
"""
import sys


def subject(line):
    i = line.find(" -> ")
    return line[:i] if i >= 0 else line[:line.find("> <") + 1]


def main():
    current, seen, dropped = None, set(), 0
    write = sys.stdout.write
    for line in sys.stdin:
        s = subject(line)
        if s != current:
            current, seen = s, set()
        if line in seen:
            dropped += 1
            continue
        seen.add(line)
        write(line)
    print(f"dropped {dropped:,} duplicate facts", file=sys.stderr)


if __name__ == "__main__":
    main()
