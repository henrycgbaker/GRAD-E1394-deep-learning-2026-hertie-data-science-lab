"""The workshop map for the five Day 2 sessions, drawn by the Day 1 generator (s0-workshop-map.py), so the Day 2 and
Day 1 maps share one geometry and one set of labels.

Each map is the generator's draw("attn"): the 'sequences & text' column in colour ('RNN · attention · transformer'
above 'large language models'), with one name in bold and, from S8, more of the map in colour:
  s5-map-sequence      RNN in bold                                                 (S5 Sequence data: RNNs)
  s6-map-attention     attention in bold                                           (S6 Transformers I: Attention)
  s7-map-transformers  transformer in bold                                         (S7 Transformers II: The model)
  s8-map-llm           large language models in bold + the pretrained band         (S8 LLMs: the model)
  s9-map-llm-use       as S8 + the 'fine-tune · prompt · RAG' practice box         (S9 LLMs: in use)
The generator is loaded as a module (its own draw(...) calls run only as a script), so building this script never
rewrites the Day 1 maps. The figure build's cache does not see that dependency (a hyphenated file is not an import):
after changing the generator, rebuild with --force or run this script."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("s0_workshop_map", Path(__file__).with_name("s0-workshop-map.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

gen.draw("attn", "s5-map-sequence", bold="RNN")
gen.draw("attn", "s6-map-attention", bold="attention")
gen.draw("attn", "s7-map-transformers", bold="transformer")
gen.draw("attn", "s8-map-llm", lit=("pretrained",), bold=gen.SEQ_LLM)
gen.draw("attn", "s9-map-llm-use", lit=("pretrained", "rag"), bold=gen.SEQ_LLM)
