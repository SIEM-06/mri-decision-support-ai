"""Checks on the static page that need no browser. The pure JavaScript helpers are tested in tests/js."""

import re
from pathlib import Path

import nibabel as nib
import numpy as np

from src.brats.analysis import analyze_segmentation

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
HTML = (FRONTEND / "index.html").read_text(encoding="utf-8")


def test_numbers_on_the_start_screen_are_those_of_the_sample():
    """They are typed into the page, so this fails if the sample or the measuring changes."""
    mask = nib.load(ROOT / "backend" / "assets" / "sample" / "seg_1.nii.gz")
    analysis = analyze_segmentation(np.asarray(mask.dataobj), mask.affine)
    volume = f"{analysis['volumes_cm3']['WT']:.1f} cm³".replace(".", ",")
    size = "{long:.0f} × {short:.0f} mm".format(**analysis["diameters_mm"])
    assert f">{volume}<" in HTML and f">{size}<" in HTML


def test_every_id_is_used_once():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    assert sorted(ids) == sorted(set(ids))


def test_ids_the_scripts_ask_for_exist():
    for name in ("app", "start", "import", "panel", "followup", "change", "exports", "quality", "charts", "viewer"):
        script = (FRONTEND / f"{name}.js").read_text(encoding="utf-8")
        asked = set(re.findall(r'(?:\$|say)\("([a-z0-9-]+)"', script)) - {"tool-stability"}    # optional viewer button
        made = set(re.findall(r'\bid: "([^"]+)"', script))              # elements the script builds itself
        missing = {i for i in asked - made if f'id="{i}"' not in HTML}
        assert not missing, f"{name}.js: {missing}"


def test_server_text_never_becomes_markup():
    """Series descriptions and messages come from files made elsewhere. innerHTML is allowed for fixed text only."""
    for script in FRONTEND.glob("*.js"):
        text = script.read_text(encoding="utf-8")
        assert "insertAdjacentHTML" not in text and "outerHTML" not in text, script.name
        for value in re.findall(r"innerHTML\s*=\s*(`[^`]*`|[^;\n]*)", text):
            assert value[0] in "`\"'" and "${" not in value and "+" not in value, f"{script.name}: {value[:60]}"


def test_dicom_export_says_that_it_carries_the_identity():
    dialog = HTML[HTML.index('id="export-dicom"'):HTML.index('id="export-save"')]
    assert "hastanın kimliğini taşır" in dialog


def test_page_loads_nothing_from_the_internet():
    for tag in re.findall(r"<(?:script|link|img|iframe)[^>]*>", HTML):
        assert "http" not in tag, tag
    for script in FRONTEND.glob("*.js"):
        assert not re.search(r"""(?:fetch|import)[^\n]*["']https?:""", script.read_text(encoding="utf-8")), script.name
