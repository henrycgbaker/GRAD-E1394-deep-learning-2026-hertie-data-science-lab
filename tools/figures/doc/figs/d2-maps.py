"""The workshop map for the five Day 2 sessions, made with the Day 1 generator (s0-workshop-map.py) unchanged.

The generator's draw("attn") lights the 'sequences & text' column; each session then draws its own boxes on top,
on exactly the generator's geometry, so the five maps and the Day 1 maps sit on the same pixels:
  s5-map-sequence      column; inner box with RNN in bold                     (S5 Sequence data: RNNs)
  s6-map-attention     column; attention in bold                              (S6 Attention)
  s7-map-transformers  column; transformer in bold                            (S7 Transformers)
  s8-map-llm           column; language models in bold + the pretrained band  (S8 LLMs: the model)
  s9-map-llm-use       as S8 + the 'fine-tune · prompt · RAG' practice box    (S9 LLMs: in use)
Day 2 labels in the column (the Day 1 maps keep 'attention · transformers' and the dashed 'RNN/LSTM — history'):
  inner box   'RNN · attention · transformer'   (S5, S6, S7, read left to right)
  lower box   'large language models'           (S8, S9; solid, no longer a dashed 'history' aside)
The generator is read as source and its draw() defined without running its own draw(...) calls, so building
this script never rewrites the Day 1 maps."""
import sys
from pathlib import Path

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import s1_common
from s1_common import OUT, box, tint, BLUE, TEAL, PLUM, INK

GEN = Path(__file__).with_name("s0-workshop-map.py")
INNER = ["RNN", "attention", "transformer"]
LLM = "large language models"
IW = 510


def generator_draw():
    """draw() from the Day 1 generator, without the generator's own module-level draw(...) calls."""
    src = GEN.read_text()
    ns = {"__name__": "s0_workshop_map"}
    exec(compile(src[:src.index("\ndraw(")], str(GEN), "exec"), ns)
    return ns["draw"]


def words(items, bold):
    """'a · b · c' in Computer Modern with the item at index `bold` in bold."""
    parts = [(r"\mathbf{%s}" if k == bold else r"\mathrm{%s}") % s.replace(" ", r"\ ") for k, s in enumerate(items)]
    return "$" + r"\mathrm{\ ·\ }".join(parts) + "$"


def session(stem, bold=None, llm=False, pretrained=False, practice=False):
    captured = {}
    save = s1_common.Canvas.save
    s1_common.Canvas.save = lambda self, *a, **k: captured.setdefault("c", self)   # keep the canvas open
    try:
        generator_draw()("attn", stem)
    finally:
        s1_common.Canvas.save = save
    c = captured["c"]
    Z = 20                                         # above everything the generator drew (its text is at z = 7)
    # the column's two boxes, on the generator's centres (1610, 605) and (1610, 712); wider than its 450 so the
    # three names fit at the generator's font size (the column itself is 560 wide)
    box(c, 1610, 605, IW, 76, ec=BLUE, fc="white", lw=3.0, r=14, z=Z)
    c.text(1610, 605, words(INNER, bold), fs=17, color=INK, z=Z + 1)
    box(c, 1610, 712, IW, 72, ec=BLUE, fc="white", lw=3.0, r=14, z=Z)
    lab = r"\mathbf{%s}" if llm else r"\mathrm{%s}"
    c.text(1610, 712, "$" + lab % LLM.replace(" ", r"\ ") + "$", fs=17, color=INK, z=Z + 1)
    if pretrained:                                  # LLMs are the pretrained band on top of the column
        box(c, 1000, 320, 1760, 92, ec=TEAL, fc=tint(TEAL, 0.16), lw=3.4, r=14, z=Z)
        c.text(1000, 320, s1_common.W("pretrained models on top of all of these", bf=True), fs=17, color=TEAL,
               z=Z + 1)
    if practice:                                    # S9: adapting them
        box(c, 255, 165, 400, 76, ec=PLUM, fc=tint(PLUM, 0.14), lw=4.2, r=14, z=Z)
        c.text(255, 165, s1_common.W("fine-tune · prompt · RAG"), fs=16, color=INK, z=Z + 1)
    save(c, stem, OUT)


session("s5-map-sequence", bold=0)
session("s6-map-attention", bold=1)
session("s7-map-transformers", bold=2)
session("s8-map-llm", llm=True, pretrained=True)
session("s9-map-llm-use", llm=True, pretrained=True, practice=True)
