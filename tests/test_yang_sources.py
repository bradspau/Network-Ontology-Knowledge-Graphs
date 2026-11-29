"""YANG sources under yang/: complete, valid, laid out by layer, no duplicates."""
import re
import subprocess
import sys
from collections import defaultdict

import pytest

from helpers import REPO

YANG = REPO / "yang"
ALL_FILES = sorted(YANG.glob("*/*.yang"))
LAYER_FOLDERS = ["common"] + sorted(d.name for d in YANG.iterdir() if d.is_dir() and d.name.startswith("layer"))


def module_name(path):
    return re.sub(r"@.*$", "", path.stem)


def imports(path):
    return re.findall(r"^\s*import\s+([a-z0-9-]+)", path.read_text(), re.M)


def layer_rank(folder):
    """common = 0, layerN-* = N, extension folders (e.g. simap) = 99."""
    if folder == "common":
        return 0
    m = re.match(r"layer(\d+)-", folder)
    return int(m.group(1)) if m else 99


def test_every_import_resolves():
    """Each imported module has a file somewhere under yang/ (missing ones used to leave augments unconverted)."""
    available = {module_name(f) for f in ALL_FILES}
    missing = sorted({f"{f.parent.name}/{f.name} -> {imp}" for f in ALL_FILES for imp in imports(f) if imp not in available})
    assert not missing, "imports with no module file:\n" + "\n".join(missing)


def test_file_name_matches_module_statement():
    """URI module names come from the file name, so it must equal the 'module' statement."""
    bad = []
    for f in ALL_FILES:
        m = re.search(r"^\s*(?:sub)?module\s+([a-z0-9-]+)", f.read_text(), re.M)
        if m and m.group(1) != module_name(f):
            bad.append(f"{f.parent.name}/{f.name}: module {m.group(1)}")
    assert not bad, "\n".join(bad)


def test_no_module_in_two_folders():
    """A module file in two folders is staged once and silently shadows the other copy."""
    where = defaultdict(list)
    for f in ALL_FILES:
        where[module_name(f)].append(f.parent.name)
    dups = {m: d for m, d in where.items() if len(d) > 1}
    assert not dups, f"modules in several folders: {dups}"


def test_layering_rule():
    """A layered module only imports modules from its own or a lower layer (common < layer1 < layer2 ...)."""
    folder_of = {module_name(f): f.parent.name for f in ALL_FILES}
    bad = []
    for f in ALL_FILES:
        if f.parent.name not in LAYER_FOLDERS:
            continue                                       # extension folders may import anything
        for imp in imports(f):
            if imp in folder_of and layer_rank(folder_of[imp]) > layer_rank(f.parent.name):
                bad.append(f"{f.parent.name}/{f.name} imports {imp} from {folder_of[imp]}")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("path", ALL_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_pyang_validates(path):
    """pyang reports no errors (warnings such as unused imports are allowed)."""
    search = ":".join(str(d) for d in sorted(YANG.iterdir()) if d.is_dir())
    proc = subprocess.run([sys.executable, "-m", "pyang", "-p", search, str(path)], capture_output=True, text=True)
    errors = [l for l in (proc.stdout + proc.stderr).splitlines() if ": error:" in l]
    assert not errors, "\n".join(errors)


def test_hand_corrected_modules_keep_their_header():
    """Modules corrected by hand say so at the top (re-check them when newer revisions are published)."""
    for f in [*sorted((YANG / "simap").glob("*.yang")), YANG / "layer1-physical" / "ietf-power-and-energy.yang"]:
        head = "\n".join(f.read_text().splitlines()[:8]).lower()
        assert "correct" in head, f"{f.name}: missing hand-correction header"
