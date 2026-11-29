"""Converter behaviour on small fixture YANG modules (tests/fixtures/yang) for cases the real models don't exercise."""
import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, XSD

from conftest import convert_fixture as convert
from helpers import EX, SH, run_pyshacl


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
