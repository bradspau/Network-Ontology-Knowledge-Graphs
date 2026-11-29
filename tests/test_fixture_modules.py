"""Converter behaviour on small fixture YANG modules (tests/fixtures/yang) for cases the real models don't exercise."""
import shutil

import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, XSD

from conftest import run_converter
from helpers import EX, REPO, SH, run_pyshacl

FIXTURES = REPO / "tests" / "fixtures" / "yang"


@pytest.fixture(scope="module")
def fixture_root(tmp_path_factory):
    """A layered yang root: the fixture modules plus the common modules they import."""
    root = tmp_path_factory.mktemp("yang-root")
    (root / "common").mkdir()
    for name in ("ietf-routing-types@2017-12-04.yang", "ietf-yang-types@2013-07-15.yang", "ietf-inet-types@2013-07-15.yang"):
        shutil.copy(REPO / "yang" / "common" / name, root / "common" / name)
    shutil.copytree(FIXTURES / "layer1-fixtures", root / "layer1-fixtures")
    return root


def convert(fixture_root, tmp_path, module):
    ttl, shacl, _ = run_converter(["--only", module], tmp_path, module.split(".")[0], yang_root=fixture_root)
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl)


def test_units_inherited_and_overridden(fixture_root, tmp_path):
    """A leaf inherits its typedef's units; its own 'units' overrides; disagreeing leaves -> no property unit."""
    g, sh = convert(fixture_root, tmp_path, "unit-test.yang")
    hold = {str(s).rsplit("/", 2)[-2]: str(u) for s in sh.subjects(SH.path, EX.hold) for u in sh.objects(s, EX.unit)}
    assert hold == {"a": "seconds", "b": "minutes"}
    assert (EX.hold, EX.unit, None) not in g                                   # leaves disagree
    assert (EX.delay, EX.unit, Literal("milliseconds")) in g                   # leaves agree


@pytest.mark.parametrize("values,expect", [
    ({"lower-port": (10, XSD.unsignedShort), "upper-port": (20, XSD.unsignedShort)}, True),
    ({"lower-port": (30, XSD.unsignedShort), "upper-port": (20, XSD.unsignedShort)}, False),
    ({"prio": (2, XSD.unsignedByte), "classes": (4, XSD.unsignedByte)}, True),
    ({"prio": (4, XSD.unsignedByte), "classes": (4, XSD.unsignedByte)}, False),
])
def test_must_comparisons(fixture_root, tmp_path, values, expect):
    """must '. <= ../upper-port' and 'current() < ../classes' are enforced."""
    g, sh = convert(fixture_root, tmp_path, "mw-test.yang")
    d = rdflib.Graph(); x = URIRef("urn:x")
    d.add((x, RDF.type, URIRef(f"{EX}mw-test/range")))
    for k, (v, dt) in values.items():
        d.add((x, EX[k], Literal(v, datatype=dt)))
    assert (not run_pyshacl(d, sh, g)) is expect
