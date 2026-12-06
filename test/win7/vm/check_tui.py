import json
import os
import sys

from parse_tui import render


def read_spec(spec_path):
    contains = []
    not_contains = []
    with open(spec_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line[0] == "+":
                contains.append(line[1:])
            elif line[0] == "-":
                not_contains.append(line[1:])
    return contains, not_contains


def main():
    log_path = sys.argv[1]
    cols = int(sys.argv[2])
    rows = int(sys.argv[3])
    contains, not_contains = read_spec(sys.argv[4])

    screen = render(log_path, cols, rows)
    text = "\n".join(screen.display)
    screen_path = os.path.splitext(log_path)[0] + f".{cols}x{rows}.screen.txt"
    with open(screen_path, "w", encoding="utf-8") as f:
        f.write(text)

    missing = [item for item in contains if item not in text]
    forbidden = [item for item in not_contains if item in text]
    ok = not missing and not forbidden
    print(json.dumps({
        "ok": ok,
        "missing": missing,
        "forbidden": forbidden,
        "screen": screen_path,
    }))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
