"""The workshop map for the six Day 2 sessions, drawn by the Day 1 generator (s0-workshop-map.py), so the Day 2 and
Day 1 maps share one geometry and one set of labels.

Each map is the generator's draw("attn"): the 'sequences & text' column in colour ('RNN · attention · transformer'
above 'large language models'), with one name in bold (none in S5) and, from S9, more of the map in colour
(the file names keep the numbering of the five-session Day 2 they were made for):
  s5-map-sequence-lm   the column only, nothing in bold                            (S5 Sequence data & language modelling)
  s5-map-sequence      RNN in bold                                                 (S6 Recurrence: RNNs)
  s6-map-attention     attention in bold                                           (S7 Transformers I: Attention)
  s7-map-transformers  transformer in bold                                         (S8 Transformers II: The architecture)
  s8-map-llm           large language models in bold + the pretrained band         (S9 LLMs I: The model)
  s9-map-llm-use       as S9 + the 'fine-tune · prompt · RAG' practice box         (S10 LLMs II: In use)
The generator is loaded as a module (its own draw(...) calls run only as a script), so building this script never
rewrites the Day 1 maps. The figure build's cache does not see that dependency (a hyphenated file is not an import):
after changing the generator, rebuild with --force or run this script.
(Henry, 2026-11-27: "for now slides 9 & 10 are out of scope": the S5-S8 maps are drawn with llm=False, no 'large
language models' box; the S9/S10 maps are kept as they were.)"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("s0_workshop_map", Path(__file__).with_name("s0-workshop-map.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

gen.draw("attn", "s5-map-sequence-lm", llm=False)
gen.draw("attn", "s5-map-sequence", bold="RNN", llm=False)
gen.draw("attn", "s6-map-attention", bold="attention", llm=False)
gen.draw("attn", "s7-map-transformers", bold="transformer", llm=False)
gen.draw("attn", "s8-map-llm", lit=("pretrained",), bold=gen.SEQ_LLM)
gen.draw("attn", "s9-map-llm-use", lit=("pretrained", "rag"), bold=gen.SEQ_LLM)
