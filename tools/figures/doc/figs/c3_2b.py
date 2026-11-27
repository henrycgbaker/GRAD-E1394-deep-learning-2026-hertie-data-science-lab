"""c3_2b: switch for decision 2b (glow rule). C3_GLOW=2b renders the 2b version: every data block that is the direct
product of a named learned weight glows in that weight's colour (and its name is lifted and coloured). Default off.
    GLOW_PRODUCTS  bool        SUF  "-2b" when on, else ""        LIFT  name lift (22 units) when on, else 0
    pglow(c, x0, y0, w, h, col)  glow only when GLOW_PRODUCTS"""
import os
from c3_style import glow

GLOW_PRODUCTS = os.environ.get("C3_GLOW", "") == "2b"
SUF = "-2b" if GLOW_PRODUCTS else ""
LIFT = 22 if GLOW_PRODUCTS else 0


def pglow(c, x0, y0, w, h, col, **kw):
    if GLOW_PRODUCTS:
        glow(c, x0, y0, w, h, col, **kw)


def ncol(col, default="#555555"):
    """colour of a product's name: the weight's colour in 2b, else `default`."""
    return col if GLOW_PRODUCTS else default
