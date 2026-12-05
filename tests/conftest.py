"""Shared fixtures for the yang4owl conformance suite.

The converter is run once per test session into a temporary directory (nothing is written to
output/), producing the four committed outputs. Tests then check those graphs against the YANG
sources, the committed outputs, the ABox in data-sets/ and the README.

Run from the repository root:  venv/bin/python -m pytest tests
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import rdflib

from helpers import BASE_URI, DATA_FILES, REPO, SH, load_shapes_for_pyshacl

# name -> (converter arguments, output basename, html basename)
OUTPUTS = {
    "combined": (["--layer", "all", "--modules", "ietf-ni-location.yang"], "ietf-model-python2", "ietf-model-python2"),
    "network-topology": (["--only", "ietf-network-topology@2018-02-26.yang"],
                         "ietf-network-topology@2018-02-26-python2", "ietf-network-topology@2018-02-26"),
    "simap-topology": (["--only", "ietf-simap-topology.yang"], "ietf-simap-topology-04-python2", "ietf-simap-topology-04"),
    "simap-features": (["--only", "ietf-simap-features.yang"], "ietf-simap-features-01-python2", "ietf-simap-features-01"),
    "simap": (["--only", "ietf-simap-topology.yang", "ietf-simap-features.yang"], "ietf-simap-python2", "ietf-simap"),
}


def run_converter(args, out_dir: Path, basename: str, yang_root: Path = REPO / "yang", html: str = None,
                  env: dict = None):
    """Run yang4owl.py; return (ttl path, shacl path, combined stdout/stderr log)."""
    ttl = out_dir / f"{basename}.ttl"
    cmd = [sys.executable, str(REPO / "yang4owl.py"), "--yang-root", str(yang_root), *args,
           "--base-uri", BASE_URI, "--output", str(ttl)]
    if html:
        cmd += ["--html", str(out_dir / f"{html}.html")]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900,
                          env={**os.environ, **env} if env else None)
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"yang4owl.py failed ({' '.join(args)}):\n{log[-3000:]}"
    return ttl, ttl.with_suffix(".shacl"), log


@pytest.fixture(scope="session")
def generated(tmp_path_factory):
    """All four outputs, freshly generated. {name: (ttl, shacl, log)}"""
    out = tmp_path_factory.mktemp("generated")
    return {name: run_converter(args, out, base, html=html) for name, (args, base, html) in OUTPUTS.items()}


@pytest.fixture(scope="session")
def tbox(generated):
    return rdflib.Graph().parse(generated["combined"][0])


@pytest.fixture(scope="session")
def shacl(generated):
    return rdflib.Graph().parse(generated["combined"][1])


@pytest.fixture(scope="session")
def combined_log(generated):
    return generated["combined"][2]


@pytest.fixture(scope="session")
def pyshacl_shapes(shacl):
    """The combined SHACL with XSD regex classes made Python-compatible (pyshacl uses Python re)."""
    return load_shapes_for_pyshacl(shacl)


@pytest.fixture(scope="session")
def abox_store(generated):
    """pyoxigraph store holding the generated combined TBox and every ABox file (RDF-star capable)."""
    from pyoxigraph import RdfFormat, Store
    store = Store()
    store.load(path=str(generated["combined"][0]), format=RdfFormat.TURTLE)
    for f in DATA_FILES:
        store.load(path=str(REPO / "data-sets" / f), format=RdfFormat.TURTLE)
    return store


@pytest.fixture(scope="session")
def yang_ctx():
    """pyang context over the folders the combined TBox converts (common + layer*), validated."""
    from pyang import context, repository
    dirs = [REPO / "yang" / "common"] + sorted(d for d in (REPO / "yang").iterdir() if d.is_dir() and d.name.startswith("layer"))
    ctx = context.Context(repository.FileRepository(":".join(str(d) for d in dirs)))
    for d in dirs:
        for f in sorted(d.glob("*.yang")):
            ctx.add_module(str(f), f.read_text())
    ctx.validate()
    return ctx


@pytest.fixture(scope="session")
def shape_targets(shacl):
    return sorted(set(shacl.objects(None, SH.targetClass)), key=str)


FIXTURES = REPO / "tests" / "fixtures" / "yang"


@pytest.fixture(scope="session")
def fixture_root(tmp_path_factory):
    """A layered yang root: the fixture modules (tests/fixtures/yang) plus the common modules they import."""
    root = tmp_path_factory.mktemp("yang-root")
    (root / "common").mkdir()
    for name in ("ietf-routing-types@2017-12-04.yang", "ietf-yang-types@2013-07-15.yang", "ietf-inet-types@2013-07-15.yang"):
        shutil.copy(find_yang(name), root / "common" / name)
    shutil.copytree(FIXTURES / "layer1-fixtures", root / "layer1-fixtures")
    return root


def convert_fixture(fixture_root, out_dir, module):
    """Convert one fixture module (+ imports); return (tbox, shacl) graphs."""
    ttl, shacl, _ = run_converter(["--only", module], out_dir, module.split(".")[0], yang_root=fixture_root)
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl)


def find_yang(name):
    """A YANG file in yang/<folder>/ or yang/<folder>/archive/."""
    hits = sorted((REPO / "yang").glob(f"*/{name}")) + sorted((REPO / "yang").glob(f"*/archive/{name}"))
    assert hits, f"{name} not found under yang/"
    return hits[0]


# Archived models (yang/<folder>/archive/) are not part of the ontology, but they are real RFC modules that
# exercise converter features the active models don't (VPN must/when, mandatory choices, ...), so the suite
# still converts them, from a temporary root where each folder's archive is flattened back in.
ARCHIVED_TOP = ["ietf-l2vpn-ntw@2022-09-20.yang", "ietf-l2vpn-svc@2018-10-09.yang"]


@pytest.fixture(scope="session")
def archived(tmp_path_factory):
    """(tbox, shacl, log, pyang modules) for the archived VPN models plus their imports."""
    root = tmp_path_factory.mktemp("archived-root")
    folders = [d for d in sorted((REPO / "yang").iterdir()) if d.is_dir()]
    for d in folders:
        (root / d.name).mkdir()
        for f in sorted(d.glob("*.yang")) + sorted(d.glob("archive/*.yang")):
            shutil.copy(f, root / d.name / f.name)
    out = tmp_path_factory.mktemp("archived")
    ttl, shacl, log = run_converter(["--only", *ARCHIVED_TOP], out, "archived", yang_root=root)
    from pyang import context, repository
    dirs = [root / d.name for d in folders if d.name != "simap"]
    ctx = context.Context(repository.FileRepository(":".join(str(d) for d in dirs)))
    for d in dirs:
        for f in sorted(d.glob("*.yang")):
            ctx.add_module(str(f), f.read_text())
    ctx.validate()
    modules = [m for m in ctx.modules.values() if m.keyword == "module"]
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl), log, modules
