"""Compose an editable SVG from the studio example. Does not require model weights."""

import argparse
import base64
import json
from xml.sax.saxutils import escape
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("example", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
data = json.loads((args.example / "motions.json").read_text())["foreground"]
motion = data["motion"]
items = [
    """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1800" height="894" viewBox="0 0 1800 894">
<title>Inferring object translation from one drop point</title>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#29465a"/></marker></defs>"""
]


def rect(x, y, w, h, fill, edge="none", r=16):
    items.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="2"/>'
    )


def text(x, y, t, size=23, head=False, start=False, fill="#162f43"):
    face = "Liberation Serif,serif" if head else "Liberation Sans,sans-serif"
    items.append(
        f'<text x="{x}" y="{y}" text-anchor="{"start" if start else "middle"}" font-family="{face}" font-weight="{700 if head else 400}" font-size="{size}" fill="{fill}">{escape(t)}</text>'
    )


def arrow(d):
    items.append(
        f'<path d="{d}" fill="none" stroke="#29465a" stroke-width="3.2" stroke-linejoin="round" marker-end="url(#arrow)"/>'
    )


def photo(x, y, size, name):
    uri = base64.b64encode((args.example / (name + ".png")).read_bytes()).decode()
    items.append(
        f'<image x="{x}" y="{y}" width="{size}" height="{size}" xlink:href="data:image/png;base64,{uri}"/>'
    )


def dot(x, y, r, fill):
    items.append(
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="#18344b" stroke-width="1.2"/>'
    )


rect(0, 0, 1800, 894, "white")
text(30, 57, "Object translation from a single drop point", 46, True, True)
text(1530, 53, "Fixed camera   /   Single RGB image", 25)
rect(30, 79, 1740, 2, "#234058", r=0)
rect(22, 107, 250, 650, "#e9edf9", "#abbbd8", 25)
text(147, 150, "Shared geometry", 29, True)
photo(65, 173, 164, "source")
text(147, 366, "Source image  I")
photo(46, 399, 96, "mask")
photo(152, 399, 96, "depth")
text(94, 522, "Mask M", 20)
text(200, 522, "Depth D", 20)
rect(39, 550, 216, 181, "white", "#d2daed")
text(147, 586, "Base and drop", 26, True)
text(147, 626, "p = (310, 385)")
text(147, 661, "q = (156, 443)")
text(147, 701, "Working pixels", 20)
rect(324, 106, 826, 342, "#f1ebf9", "#c6b7dd", 24)
text(350, 150, "1   Test the supporting surface", 33, True, True)
rect(346, 172, 335, 252, "#e8f3ff", "#bdd7ec")
text(513, 206, "Paired depth samples", 26, True)
for side in [-1, 1]:
    for i in range(17):
        dot(594 - i * 10 + side * 20, 255 + i * 6, 3.5, "#3da3aa" if side < 0 else "#9676c5")
arrow("M594 247 L434 343")
text(615, 240, "p", 22, True)
text(394, 356, "q", 22, True)
text(513, 389, "Exclude selected pixels", 21)
rect(726, 172, 402, 252, "#e8f3ff", "#bdd7ec")
text(927, 207, "Fit two inverse-depth planes", 26, True)
text(927, 251, "1/Z = au + bv + c", 30, True)
text(927, 293, "Check all thirds of the path", 22)
text(927, 327, "Compare both endpoint depths", 22)
text(927, 370, "Same surface mode can retry", 20)
text(927, 397, "farther from the center line", 20)
arrow("M681 300 H722")
rect(324, 474, 826, 283, "#e9f5e8", "#b3d6b7", 24)
text(350, 517, "2   Resolve depth", 33, True, True)
rect(346, 541, 335, 194, "#f6fbf4", "#cde5cc")
text(513, 579, "Local evidence", 27, True)
text(513, 619, "7 × 5 depth patches")
text(513, 659, "Log ratio + vertical drag", 22)
text(513, 701, "Calibrated log scale μ", 22)
rect(726, 541, 402, 194, "#f6fbf4", "#cde5cc")
text(927, 579, "Support choice", 27, True)
text(927, 619, "Compare predictions", 23)
text(927, 659, "Select a surface estimate", 21)
text(927, 701, "or use calibrated motion", 21)
arrow("M681 638 H722")
arrow("M272 438 H298 V300 H342")
arrow("M298 438 V638 H342")
rect(1196, 211, 268, 447, "#fff2d4", "#e9bc59", 24)
text(1330, 258, "3   Infer motion", 29, True)
text(1330, 308, "If toward camera,", 22)
text(1330, 340, "condition on growth", 21)
text(1330, 394, "r = Zₜ / Zₛ", 30, True)
text(1330, 439, "ΔZ / Zₛ = r − 1", 28, True)
text(1330, 485, "s = 1 / r", 28, True)
rect(1212, 509, 236, 123, "#fffaf0", "#f0dbad")
text(1330, 542, "Toward example", 22, True)
text(1330, 580, f"{-100 * motion['axialFraction']:.2f}% closer", 24)
text(1330, 613, f"{data['scale']:.3f}× width", 23)
arrow("M927 424 V538")
arrow("M1128 638 H1172 V570 H1192")
rect(1510, 107, 268, 650, "#eaf4f8", "#bfdae6", 24)
text(1644, 150, "4   Reproject", 30, True)
photo(1542, 173, 204, "foreground_placement")
text(1644, 407, "Equal time steps", 22)
photo(1542, 439, 204, "foreground_final")
text(1644, 679, "Visibility test", 23)
text(1644, 713, "+ alpha composite", 22)
arrow("M1464 438 H1506")
rect(22, 786, 1756, 84, "#f8fafb", "#cad6dc", 18)
text(55, 837, "Trajectory", 27, True, True)
text(414, 837, "t  ∈  [0, 1]     •     constant 3D velocity", 22)
text(887, 837, "s(t) = 1 / (1 − t + tr)", 27, True)
text(1414, 837, "p(t) = ((1 − t)p + trq) / (1 − t + tr)", 27, True)
items.append("</svg>")
args.output.write_text("\n".join(items))
