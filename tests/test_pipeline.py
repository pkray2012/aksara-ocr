"""End to end on rendered lines. Skipped when no model set is installed (tools/fetch_models.py)."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont, features

from aksara_ocr import models, pipeline
from aksara_ocr.metrics import clean

FONTS = Path(__file__).resolve().parents[1] / "data" / "fonts"
pytestmark = [
    pytest.mark.skipif(not models.model_sets(), reason="no model set in models/"),
    pytest.mark.skipif(not features.check("raqm"), reason="Pillow without Raqm cannot shape aksara"),
]


def render(text: str, font: Path, px: int = 48) -> np.ndarray:
    f = ImageFont.truetype(str(font), px, layout_engine=ImageFont.Layout.RAQM)
    x0, y0, x1, y1 = f.getbbox(text)
    img = Image.new("L", (x1 - x0 + 80, y1 - y0 + 60), 255)
    ImageDraw.Draw(img).text((40 - x0, 30 - y0), text, font=f, fill=0)
    return np.array(img)


@pytest.mark.parametrize("script,text,font", [
    ("jawa", "ꦲꦤꦕꦫꦏꦢꦠꦱꦮꦭ", "jawa/NotoSansJavanese-Regular.ttf"),
    ("sunda", "ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ", "sunda/NotoSansSundanese-Regular.ttf"),
])
def test_reads_a_clean_line(script, text, font):
    res = pipeline.ocr_image(render(text, FONTS / font), script)
    assert clean(res["text"]) == clean(text)
    assert res["lines"] and res["lines"][0]["box"][2] > 0


def test_auto_script_picks_the_right_model():
    res = pipeline.ocr_image(render("ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ", FONTS / "sunda/NotoSansSundanese-Regular.ttf"))
    assert res["script"] == "sunda"
