import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import pyte


class TuiScreen(pyte.Screen):
    # ConEmu answers terminal queries such as DA1. pyte's default handler
    # rejects the parameters the parser passes, so accept and ignore them.
    def report_device_attributes(self, *args, **kwargs):
        return None


def render(log_path, cols, rows):
    data = open(log_path, "rb").read().decode("utf-8", "replace")
    screen = TuiScreen(cols, rows)
    stream = pyte.Stream(screen)
    stream.feed(data)
    return screen


def main():
    log_path = sys.argv[1]
    cols = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    screen = render(log_path, cols, rows)
    out_path = os.path.splitext(log_path)[0] + f".{cols}x{rows}.screen.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(screen.display))
    nonblank = sum(1 for line in screen.display if line.strip())
    print(f"wrote {out_path} nonblank={nonblank} cursor={screen.cursor.x},{screen.cursor.y}")


if __name__ == "__main__":
    main()
