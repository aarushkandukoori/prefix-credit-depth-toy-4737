"""Minimal grayscale PNG plotting with the standard library only.

Used by run_demo.py when matplotlib is not installed. Draws lines, markers,
axis frames with ticks, legends and upper-case text in a 5 x 7 pixel font,
and writes an 8-bit grayscale PNG using zlib and struct.
"""

import math
import struct
import zlib

_GLYPHS = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "+": "00000 00100 00100 11111 00100 00100 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
}
FONT = {ch: rows.split() for ch, rows in _GLYPHS.items()}
BLANK = FONT[" "]


class Canvas:
    """A white 8-bit grayscale image (0 is black, 255 is white)."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.px = bytearray([255]) * (width * height)

    def set(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, dash=None, width=1, phase=0):
        """Bresenham line; `dash` is (on, off) in pixels. Returns the dash phase."""
        x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        steep = -dy > dx
        err = dx + dy
        while True:
            if dash is None or phase % (dash[0] + dash[1]) < dash[0]:
                for o in range(width):
                    if steep:
                        self.set(x0 + o, y0, v)
                    else:
                        self.set(x0, y0 + o, v)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            phase += 1
        return phase

    def rect(self, x0, y0, x1, y1, v=0):
        self.line(x0, y0, x1, y0, v)
        self.line(x1, y0, x1, y1, v)
        self.line(x1, y1, x0, y1, v)
        self.line(x0, y1, x0, y0, v)

    def fill_rect(self, x0, y0, x1, y1, v=255):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.set(x, y, v)

    def marker(self, x, y, kind, r=3, v=0):
        """Filled marker: 'o' circle, 's' square, '^' triangle."""
        x, y = int(round(x)), int(round(y))
        for j in range(-r, r + 1):
            for i in range(-r, r + 1):
                if kind == "o":
                    inside = i * i + j * j <= r * r + 1
                elif kind == "^":
                    inside = 2 * abs(i) <= j + r
                else:
                    inside = True
                if inside:
                    self.set(x + i, y + j, v)

    def text(self, x, y, s, v=0, anchor="left"):
        """Upper-case text with its top edge at y."""
        s = s.upper()
        width = len(s) * 6 - 1
        if anchor == "center":
            x -= width // 2
        elif anchor == "right":
            x -= width
        for i, ch in enumerate(s):
            for r, row in enumerate(FONT.get(ch, BLANK)):
                for c, bit in enumerate(row):
                    if bit == "1":
                        self.set(x + i * 6 + c, y + r, v)

    def vtext(self, x, y, s, v=0):
        """Upper-case text reading bottom to top, centred vertically on y."""
        s = s.upper()
        y0 = y + (len(s) * 6 - 1) // 2
        for i, ch in enumerate(s):
            for r, row in enumerate(FONT.get(ch, BLANK)):
                for c, bit in enumerate(row):
                    if bit == "1":
                        self.set(x + r, y0 - (i * 6 + c), v)

    def save(self, path):
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """One plotting panel on a Canvas; box is (left, top, right, bottom) in pixels."""

    def __init__(self, canvas, box, xlim, ylim):
        self.c = canvas
        self.l, self.t, self.r, self.b = box
        self.xlim, self.ylim = xlim, ylim

    def tx(self, x):
        x0, x1 = self.xlim
        return self.l + (x - x0) / (x1 - x0) * (self.r - self.l)

    def ty(self, y):
        y0, y1 = self.ylim
        return self.b - (y - y0) / (y1 - y0) * (self.b - self.t)

    def frame(self, xticks, yticks, xfmt, yfmt):
        c = self.c
        c.rect(self.l, self.t, self.r, self.b)
        for x in xticks:
            px = int(round(self.tx(x)))
            c.line(px, self.b, px, self.b + 4)
            c.text(px, self.b + 7, xfmt(x), anchor="center")
        for y in yticks:
            py = int(round(self.ty(y)))
            c.line(self.l - 4, py, self.l, py)
            c.text(self.l - 7, py - 3, yfmt(y), anchor="right")

    def labels(self, title, xlabel, ylabel, ylabel_x):
        mid_x = (self.l + self.r) // 2
        self.c.text(mid_x, self.t - 16, title, anchor="center")
        self.c.text(mid_x, self.b + 22, xlabel, anchor="center")
        self.c.vtext(ylabel_x, (self.t + self.b) // 2, ylabel)

    def plot(self, xs, ys, v=0, dash=None, marker=None, width=2):
        pts = [(int(round(self.tx(x))), int(round(self.ty(y))))
               for x, y in zip(xs, ys) if y is not None and math.isfinite(y)]
        phase = 0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            phase = self.c.line(x0, y0, x1, y1, v=v, dash=dash, width=width, phase=phase)
        if marker:
            for x, y in pts:
                self.c.marker(x, y, marker, v=v)

    def legend(self, entries, loc="lower right"):
        """entries: list of (label, gray value, dash, marker)."""
        w = 36 + 6 * max(len(e[0]) for e in entries)
        h = 6 + 12 * len(entries)
        x = self.r - w - 6 if loc == "lower right" else self.l + 6
        y = self.b - h - 6
        self.c.fill_rect(x, y, x + w, y + h, 255)
        self.c.rect(x, y, x + w, y + h, 160)
        for i, (label, v, dash, marker) in enumerate(entries):
            yy = y + 9 + 12 * i
            self.c.line(x + 5, yy, x + 25, yy, v=v, dash=dash, width=2)
            if marker:
                self.c.marker(x + 15, yy, marker, v=v)
            self.c.text(x + 31, yy - 3, label)
