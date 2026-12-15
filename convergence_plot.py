"""Draw weighted midpoint errors on log-log axes using only the standard library."""

import math


def plot(path, rows, source):
    families = sorted({row["family"] for row in rows})
    levels = sorted({row["level"] for row in rows})
    styles = [("original", "Original", "#ad4b21", "7 4"),
              ("paired", "Paired", "#385796", "3 3"),
              ("corrected", "Corrected", "#00796a", "none")]
    values = [row[key] for row in rows for key, *_ in styles]
    bottom = math.floor(math.log10(min(values)))
    top = math.ceil(math.log10(max(values)))
    width = 520 * len(families)
    origin = "Archived data" if source == "archive" else "Computed data"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 464" '
           f'width="{width}" height="464" role="img" aria-labelledby="title desc">',
           '<title id="title">Curl recovery on a uniform Kuhn mesh</title>',
           f'<desc id="desc">{origin}. Weighted midpoint errors versus subdivisions per '
           'coordinate for original, paired and corrected PPR. Both axes are logarithmic.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#162c47">']
    add = svg.append

    def label(x, y, text, size=15, anchor="middle", bold=False):
        add(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{600 if bold else 400}">{text}</text>')

    def marker(key, x, y, color):
        if key == "original":
            add(f'<rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8" '
                f'fill="white" stroke="{color}" stroke-width="2"/>')
        elif key == "paired":
            add(f'<path d="M{x:.2f},{y-5:.2f} l5,9 h-10 Z" stroke="{color}" '
                'fill="white" stroke-width="2"/>')
        else:
            add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}"/>')

    def curve(key, color, dash, coords):
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        if len(coords) > 1:
            add(f'<polyline points="{points}" fill="none" stroke="{color}" '
                f'stroke-width="2.5" stroke-dasharray="{dash}"/>')
        for x, y in coords:
            marker(key, x, y, color)

    label(28, 31, "Weighted midpoint error", 20, "start", True)
    label(width - 25, 30, origin, 14, "end")
    for index, (key, name, color, dash) in enumerate(styles):
        x = width / 2 - 214 + 148 * index
        curve(key, color, dash, [(x, 64), (x + 34, 64)])
        label(x + 47, 69, name, anchor="start")

    for index, family in enumerate(families):
        left, right = 520 * index + 74, 520 * index + 486
        center = (left + right) / 2
        label(center, 105, "First family" if family == 1 else "Second family", 17, bold=True)

        def xpos(level):
            if len(levels) == 1:
                return center
            return left + 12 + (right - left - 24) * (level - levels[0]) / (levels[-1] - levels[0])

        def ypos(power):
            return 129 + 248 * (top - power) / (top - bottom)

        for power in range(bottom, top + 1):
            y = ypos(power)
            add(f'<path d="M{left} {y:g} H{right}" stroke="#dce4eb"/>')
            label(left - 11, y + 5, '10<tspan dy="-6" font-size="11">'
                  f'{str(power).replace("-", "−")}</tspan>', 14, "end")
        for level in levels:
            x = xpos(level)
            add(f'<path d="M{x:g} 129 V388" stroke="#e9eff4"/>')
            label(x, 409, str(2**level), 14)
        add(f'<path d="M{left} 121 V388 H{right}" fill="none" stroke="#778ba0"/>')
        label(center, 442, "Subdivisions per coordinate, n")
        for key, _, color, dash in styles:
            coords = [(xpos(row["level"]), ypos(math.log10(row[key])))
                      for row in rows if row["family"] == family]
            curve(key, color, dash, coords)

    add("</g></svg>")
    path.write_bytes(("\n".join(svg) + "\n").encode("utf-8"))
