"""yang/<folder>/archive/: modules no longer used by the ontology or the ABox, kept for reference.

They are outside the ontology (module discovery is one folder deep) but still convert cleanly, so the
converter stays regression-tested on them (see the `archived` fixture)."""
import re

from helpers import BASE_URI, REPO

YANG = REPO / "yang"


def _name(f):
    return f.name.split("@")[0].removesuffix(".yang")


ARCHIVED = sorted(YANG.glob("*/archive/*.yang"))
ACTIVE = sorted(YANG.glob("*/*.yang"))


def test_archive_is_not_empty():
    assert ARCHIVED


def test_active_modules_do_not_import_archived_ones():
    """Otherwise --layer / --only conversions of the active models would miss an import."""
    archived = {_name(f) for f in ARCHIVED}
    bad = [(f.name, i) for f in ACTIVE
           for i in re.findall(r"^\s*(?:import|include)\s+([\w.-]+)", f.read_text(), re.M) if i in archived]
    assert not bad, bad


def test_archived_modules_are_not_in_the_ontology(tbox):
    archived = {_name(f) for f in ARCHIVED}
    segs = {seg for t in tbox for u in t if str(u).startswith(BASE_URI) for seg in str(u)[len(BASE_URI) + 1:].split("/")}
    assert not sorted(archived & segs)


def test_archived_models_convert_cleanly(archived):
    log = archived[2]
    assert not [l for l in log.splitlines() if " - WARNING - " in l or " - ERROR - " in l]
    assert "Leafref unresolved: 0" in log and "kept as annotations: 0" in log
