"""Element builders for .excalidraw diagrams made from code.

A generator calls reset(), builds its elements, and calls save(). The output is the same for a
given seed, so regenerating with no source change gives the same file. Only native Excalidraw
shapes, so the files also open in excalidraw.com.
"""

import json
import random

E = []  # the elements of the diagram being built
_n = [0]  # the id counter

# roughness 1: Excalidraw's default hand-drawn look
BASE = dict(angle=0, fillStyle="solid", strokeWidth=2, strokeStyle="solid", roughness=1,
            opacity=100, groupIds=[], frameId=None, seed=0, version=1, versionNonce=0,
            isDeleted=False, boundElements=[], updated=1, link=None, locked=False)  # fmt: skip

INK = "#1e1e1e"
CHAR = 0.55  # Excalifont width per font-size unit: the stored text width


def reset(seed=7):
    """Start a new diagram. A fixed seed keeps regeneration byte-stable."""
    del E[:]
    _n[0] = 0
    random.seed(seed)


def nid():
    _n[0] += 1
    return f"el{_n[0]}"


def _add(**fields):
    e = dict(BASE)
    e.update(id=nid(), seed=random.randint(1, 10**6), **fields)
    E.append(e)
    return e


def box(x, y, w, h, stroke=INK, fill="transparent", round_=True, dash=None):
    return _add(type="rectangle", x=x, y=y, width=w, height=h, strokeColor=stroke,
                backgroundColor=fill, strokeStyle=dash or "solid",
                roundness={"type": 3} if round_ else None)  # fmt: skip


def ellipse(x, y, w, h, stroke=INK, fill="transparent"):
    return _add(type="ellipse", x=x, y=y, width=w, height=h, strokeColor=stroke,
                backgroundColor=fill, roundness=None)  # fmt: skip


def text(x, y, s, size=16, color=INK, align="left", w=None):
    rows = s.split("\n")
    width = w if w else max(len(r) for r in rows) * size * CHAR
    return _add(type="text", x=x, y=y, width=width, height=len(rows) * size * 1.25,
                strokeColor=color, backgroundColor="transparent", text=s, rawText=s,
                originalText=s, fontSize=size, fontFamily=5, textAlign=align,
                verticalAlign="top", baseline=int(size * 0.9), containerId=None, lineHeight=1.25,
                roundness=None)  # fmt: skip


def arrow(pts, color=INK, head="arrow", width=2):
    x0, y0 = pts[0]
    rel = [[p[0] - x0, p[1] - y0] for p in pts]
    xs, ys = [p[0] for p in rel], [p[1] for p in rel]
    return _add(
        type="arrow",
        x=x0,
        y=y0,
        width=max(xs) - min(xs),
        height=max(ys) - min(ys),
        strokeColor=color,
        backgroundColor="transparent",
        strokeWidth=width,
        strokeStyle="solid",
        points=rel,
        lastCommittedPoint=None,
        startBinding=None,
        endBinding=None,
        startArrowhead=None,
        endArrowhead=head,
        roundness=None,
    )  # sharp: elbow arrows keep their corners in excalidraw.com


def line(pts, color=INK, width=2):
    return arrow(pts, color=color, head=None, width=width)


def save(path):
    app = {"gridSize": None, "viewBackgroundColor": "#ffffff"}
    out = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": E,
           "appState": app, "files": {}}  # fmt: skip
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}  ({len(E)} elements)")
