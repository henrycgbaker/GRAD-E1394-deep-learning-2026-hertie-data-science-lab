"""S9 LLMs in use: structured output. The answer must parse, or it is lost.

One manifesto sentence ("Every pensioner will get free bus travel.") and three raw answers to it, as a model
might write them without a schema: "Economy." (right idea, wrong form: capital letter, full stop), a chatty
sentence ("This sentence is mainly about welfare, I think."), and valid JSON. Each goes through the same parser
(json.loads, then the pydantic class from the slide) into a dataframe row. The parse results are computed below
with json and the seven labels; only the JSON answer yields a row, the other two are NaN: they need hand-written
cleaning, or they are lost.

With a schema (constrained decoding, the next slide) every call returns the same shape, so all three parse. The
labels themselves can still differ (economy, welfare, welfare here): the schema fixes the form of the answer,
not whether it is right, which is what part C measures.

Frames: 1 three raw answers, the dataframe empty  2 the parser: one row, two NaN  3 with a schema: three rows.
Outputs: d2-s9-structured-output-1.png ... -3.png, .gif, static .png/.svg (= last frame)."""
import json
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s7_llm_common import (Canvas, INK, MUTED, SAGE, TERRA, OCHRE, GHOST, TT, BF, txt, rbox, arr, progress,
                              render, tint, width)

NAME = "d2-s9-structured-output"
DOMAINS = {"external", "freedom", "system", "economy", "welfare", "society", "groups"}
SENT = "Every pensioner will get free bus travel."
RAW = ['Economy.', 'This sentence is mainly about\nwelfare, I think.', '{"label": "welfare",\n "confidence": 0.8}']
SCHEMA = ['{"label": "economy",\n "confidence": 0.6}', '{"label": "welfare",\n "confidence": 0.7}',
          '{"label": "welfare",\n "confidence": 0.8}']


def parse(s):
    """json.loads, then the schema's check on the label. Returns (label, confidence) or None."""
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        return None
    if d.get("label") not in DOMAINS:
        return None
    return d["label"], float(d["confidence"])


ROWS_RAW = [parse(s.replace("\n", "")) for s in RAW]
ROWS_SCHEMA = [parse(s.replace("\n", "")) for s in SCHEMA]
assert ROWS_RAW[:2] == [None, None] and ROWS_RAW[2] == ("welfare", 0.8)
assert all(r is not None for r in ROWS_SCHEMA)
WHY = ["not JSON: needs cleaning\n(case, full stop)", "not JSON: lost,\nor a hand-written regex"]

CW, CH = 2500, 1400
YC = [450, 680, 910]                             # answer row centres
XL0, XL1 = 60, 880                               # answer boxes
XM = 1000                                        # tick / cross
XT0 = 1600                                       # dataframe
COLS = [("call", 1600, 120), ("label", 1730, 330), ("confidence", 2050, 330)]
XT1 = 2470
STEPS = ["three answers", "parse", "with a schema"]


def tick(c, x, y, col=SAGE, s=24):
    c.ax.plot([x - s, x - s * 0.3, x + s], [y, y + s * 0.7, y - s * 0.8], color=col, lw=6, zorder=8,
              solid_capstyle="round", solid_joinstyle="round")


def cross(c, x, y, col=TERRA, s=20):
    for d in (1, -1):
        c.ax.plot([x - s, x + s], [y - d * s, y + d * s], color=col, lw=6, zorder=8, solid_capstyle="round")


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 62, "structured output: every answer becomes a row", fs=32, ha="left")
    lead = "code into one of 7 domains:  "
    wl, ws = width(c, lead, 23), width(c, SENT, 23, TT)
    rbox(c, 60, 120, wl + ws + 50, 84, ec="#9a9a9a", fc="white", lw=2.4, r=12)
    txt(c, 84, 162, lead, fs=23, ha="left", color=MUTED)
    txt(c, 84 + wl, 162, SENT, fs=23, ha="left", fam=TT)

    schema = f == 3
    head = "with a schema: the same shape every call" if schema else "three raw answers, no schema"
    txt(c, XL0, 290, head, fs=25, ha="left", color=INK if schema else MUTED, fam=BF if schema else "cmr10")
    for k, y in enumerate(YC):
        s = SCHEMA[k] if schema else RAW[k]
        is_json = schema or k == 2
        rbox(c, XL0, y - 95, XL1 - XL0, 190, ec=OCHRE, fc=tint(OCHRE, 0.12 if is_json else 0.05), lw=2.6, r=14)
        txt(c, XL0 + 22, y - 66, f"answer {k + 1}", fs=21, ha="left", color=MUTED)
        txt(c, XL0 + 22, y + 22, s, fs=24, ha="left", fam=TT, linespacing=1.3)

    # the parser and the dataframe
    txt(c, (XM + XT0) / 2 - 20, 290, "parse", fs=25, color=MUTED)
    txt(c, (XM + XT0) / 2 - 20, 332, "json, then the schema", fs=21, color=MUTED)
    for name, x, w in COLS:
        txt(c, x + 20, 290, name, fs=24, ha="left", fam=TT, color=INK)
    c.ax.plot([XT0, XT1], [320, 320], color="#9a9a9a", lw=2.4, zorder=2)
    rows = ROWS_SCHEMA if schema else ROWS_RAW
    for k, y in enumerate(YC):
        c.ax.plot([XT0, XT1], [y + 115, y + 115], color="#e6e6e6", lw=1.6, zorder=1)
        txt(c, COLS[0][1] + 20, y, f"{k + 1}", fs=24, ha="left", fam=TT, color=INK if f >= 2 else GHOST)
        if f == 1:
            continue
        ok = rows[k] is not None
        arr(c, (XL1 + 12, y), (XM - 38, y), color="#9a9a9a", lw=2.8, head=20)
        (tick if ok else cross)(c, XM, y)
        if ok:
            arr(c, (XM + 44, y), (XT0 - 14, y), color=SAGE, lw=3.2, head=22)
            rbox(c, XT0, y - 46, XT1 - XT0, 92, ec="none", fc=tint(SAGE, 0.18), lw=0, r=8, z=1)
            txt(c, COLS[1][1] + 20, y, rows[k][0], fs=24, ha="left", fam=TT)
            txt(c, COLS[2][1] + 20, y, f"{rows[k][1]:.1f}", fs=24, ha="left", fam=TT)
        else:
            txt(c, XM + 46, y, WHY[k], fs=21, ha="left", color=TERRA, linespacing=1.2)
            txt(c, COLS[1][1] + 20, y, "NaN", fs=24, ha="left", fam=TT, color=TERRA)
            txt(c, COLS[2][1] + 20, y, "NaN", fs=24, ha="left", fam=TT, color=TERRA)

    if f == 2:
        txt(c, 60, 1090, "only the JSON answer parses; the other two are gone or need cleaning by hand", fs=24,
            ha="left")
    if f == 3:
        txt(c, 60, 1090, "every call returns the same shape: no cleaning, nothing lost", fs=24, ha="left")
        txt(c, 60, 1140, "the labels can still differ: the schema fixes the form, not whether it is right (part C)",
            fs=22, ha="left", color=MUTED)
    progress(c, f - 1, STEPS, CW, CH, w=520, fs=21, y=CH - 115)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], 2800, hold=5000)
    print("raw:", ROWS_RAW, "| schema:", ROWS_SCHEMA)
