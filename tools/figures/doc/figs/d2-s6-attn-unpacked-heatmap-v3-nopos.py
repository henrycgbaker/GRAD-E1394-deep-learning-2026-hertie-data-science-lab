"""S7 part E, 'Our sentence, without and with position': the 'Reading A' build of
d2-s6-attn-unpacked-heatmap-v3.py with no position vectors (D2_NOPOS=1, same weights). Writes
d2-s6-c-heatmap-v3-0..7-nopos.png, d2-s6-c-heatmap-v3-final-nopos.png and d2-s6-c-heatmap-v3-nopos.gif."""
import os
import runpy

os.environ["D2_NOPOS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(os.path.join(HERE, "d2-s6-attn-unpacked-heatmap-v3.py"), run_name="__main__")
