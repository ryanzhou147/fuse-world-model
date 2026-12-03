#!/usr/bin/env python3
"""The Fuse world model drawn as a transformer: inputs at the bottom, the space-time block (x 8)
with its residual paths in the middle, the prediction at the top, the conditioning on the right,
and notes on training and play beside the output.

Excalidraw style (Excalifont, roughness 1, pastel fills). Native shapes only, so the .excalidraw
file also opens in excalidraw.com. Run (in docs/diagrams, after npm install):
  python3 gen_system.py ../fuse-system.excalidraw
  node excalidraw-to-svg.js ../fuse-system.excalidraw /tmp/fuse-system.svg
  PNG: open the SVG in Chrome headless at its size with --force-device-scale-factor=2 and
  --screenshot=../fuse-system.png (the SVG is self-contained and not kept).
Compute (W&B run times): base run 4.6 h on a 3/7 and 3.4 h on a 2/7 H100 partition, fine-tune
0.8 h on 1/7, so about 3 H100 GPU-hours.
"""

import sys

from excalidraw_lib import CHAR, INK, arrow, box, ellipse, line, reset, save, text

GREY = "#868e96"
NOTE = "#495057"  # notes inside coloured boxes: darker than GREY to read on the fills
YELLOW = "#ffec99"
GREEN = "#b2f2bb"
BLUE = "#a5d8ff"
VIOLET = "#d0bfff"
RED = "#ffc9c9"
ORANGE = "#ffd8a8"
PALE = "#f1f3f5"
CX = 620  # the centre of the main column
LEFT, WIDE = 470, 300  # the main column's boxes
RES = 448  # x of the residual paths

reset(11)


def label(cx, y, s, size=15, color=INK):
    tw = len(s) * size * CHAR
    text(cx - tw / 2, y, s, size, color, align="center", w=tw)


def node(x, y, w, h, rows, fill, size=16):
    """A box with its rows centred: the first row is the name, the rest are grey notes."""
    box(x, y, w, h, INK, fill)
    y0 = y + (h - len(rows) * size * 1.4) / 2
    for k, s in enumerate(rows):
        label(x + w / 2, y0 + k * size * 1.4, s, size if k == 0 else size - 2,
              INK if k == 0 else NOTE)  # fmt: skip


def plus(cx, cy):
    ellipse(cx - 17, cy - 17, 34, 34, INK, "#ffffff")
    label(cx, cy - 12, "+", 20)


def frames_icon(x, y, s=80):
    """3 stacked frames of the arena, the front one with its cell grid."""
    for k in range(3):
        box(x + 15 * k, y + 15 * k, s, s, INK, GREEN, round_=False)
    fx, fy = x + 30, y + 30
    for k in (1, 2):
        line([(fx + s * k / 3, fy), (fx + s * k / 3, fy + s)], GREY, width=1)
        line([(fx, fy + s * k / 3), (fx + s, fy + s * k / 3)], GREY, width=1)


text(40, 24, "Fuse: a multiplayer world model of Bomberman", 26)
text(42, 62, "31.5M-parameter diffusion transformer", 16, GREY)

# the output and the head
node(LEFT, 120, WIDE, 64, ["Predicted next frame", "the whole arena"], GREEN)
node(LEFT, 220, WIDE, 46, ["Linear head"], YELLOW)
arrow([(CX, 218), (CX, 188)])
node(LEFT, 300, WIDE, 42, ["AdaLN"], YELLOW)
arrow([(CX, 298), (CX, 268)])

# the block, 8 times: each unit is AdaLN -> sublayer -> gate -> add, with a residual path
box(420, 372, 400, 830, GREY, PALE, dash="dashed")
text(352, 760, "8 x", 30)
units = [
    (1180, ["Spatial attention", "within a frame, 2D RoPE"], VIOLET),
    (910, ["Temporal attention", "across frames, causal, 1D RoPE"], BLUE),
    (640, ["Feed-forward", "SwiGLU"], GREEN),
]
for base, rows, fill in units:
    node(LEFT, base - 70, WIDE, 40, ["AdaLN"], YELLOW)
    node(LEFT, base - 180, WIDE, 74, rows, fill)
    arrow([(CX, base - 72), (CX, base - 104)])
    arrow([(CX, base - 182), (CX, base - 211)])
    text(CX + 10, base - 208, "x gate", 13, GREY)
    plus(CX, base - 230)
    line([(CX, base), (RES, base), (RES, base - 230)], GREY)
    arrow([(RES, base - 230), (CX - 19, base - 230)], GREY)
    if base != 1180:
        arrow([(CX, base + 22), (CX, base - 28)])  # from the add below
arrow([(CX, 392), (CX, 344)])
arrow([(CX, 1258), (CX, 1152)])

# the inputs
node(LEFT, 1260, WIDE, 46, ["Linear embedding"], YELLOW)
node(LEFT, 1336, WIDE, 46, ["Patchify: 1 token per arena cell"], YELLOW)
arrow([(CX, 1334), (CX, 1308)])
frames_icon(440, 1420)
label(495, 1540, "Context: last 1.8 s", 15)
label(495, 1562, "+ a memory frame", 13, NOTE)
arrow([(495, 1418), (495, 1384)])
ellipse(660, 1446, 190, 56, INK, RED)
label(755, 1466, "Noisy next frame", 15)
arrow([(745, 1444), (745, 1384)])

# the conditioning
node(880, 1440, 170, 60, ["Actions of", "all 4 players"], ORANGE, size=15)
node(1070, 1440, 170, 60, ["Noise level t"], RED, size=15)
node(880, 1350, 170, 50, ["Embed + MLP"], YELLOW, size=15)
node(1070, 1350, 170, 50, ["sin, cos + MLP"], YELLOW, size=15)
arrow([(965, 1438), (965, 1402)])
arrow([(1155, 1438), (1155, 1402)])
plus(1060, 1290)
arrow([(965, 1348), (965, 1290), (1041, 1290)])
arrow([(1155, 1348), (1155, 1290), (1079, 1290)])
node(930, 1180, 260, 56, ["SiLU", "each AdaLN has its own Linear"], VIOLET, size=15)
arrow([(1060, 1271), (1060, 1238)])
line([(1060, 1178), (1060, 321)])
for y in (1130, 860, 590, 321):
    arrow([(1060, y), (774, y)])
text(1070, 740, "condition c", 14, GREY)

# training and play, beside the output
training = ["Training", "flow-matching loss on the", "predicted frame", "1,000 h of bot play",
            "about 3 H100 GPU-hours"]  # fmt: skip
node(40, 96, 330, 150, training, BLUE)
arrow([(468, 152), (372, 152)])
node(880, 86, 360, 176, ["Play: 20 fps on one consumer GPU", "each player's view is cut",
                         "from the predicted arena", "2 denoising steps",
                         "KV cache: context encoded once", "CUDA graphs (torch.compile)"],
     ORANGE)  # fmt: skip
arrow([(772, 152), (878, 152)])

save(sys.argv[1] if len(sys.argv) > 1 else "../fuse-system.excalidraw")
