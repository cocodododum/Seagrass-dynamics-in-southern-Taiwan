# Fig. 5: combine panels a-d and e
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
from PIL import Image

# --- Combine
top = Image.open(RP.FIGURES / 'fig5ad_p0.05.png').convert('RGB')
e = Image.open(RP.FIGURES / 'Fig5e_panel_4site.png').convert('RGB').resize((3460, 915), Image.LANCZOS)
canvas = Image.new('RGB', (top.width, 2843), 'white')
canvas.paste(top, (0, 0))
canvas.paste(e, (149, top.height + 39))
canvas.save(RP.FIGURES / 'Fig5.png')
