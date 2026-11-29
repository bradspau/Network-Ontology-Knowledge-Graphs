"""RFC 7950 type restrictions, checked on the synthetic fixture facets-test.yang (the real models don't use
most of them): each case converts a single-leaf instance and validates it with pyshacl."""
import sys
from decimal import Decimal

import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, XSD

from conftest import convert_fixture
from helpers import EX, REPO, run_pyshacl

sys.path.insert(0, str(REPO))
from yang4owl import YangFacets, YANGTypeResolver  # noqa: E402


@pytest.fixture(scope="module")
def facets(fixture_root, tmp_path_factory):
    return convert_fixture(fixture_root, tmp_path_factory.mktemp("facets"), "facets-test.yang")


def conforms(facets, leaf, value, datatype):
    tbox, shacl = facets
    d = rdflib.Graph()
    x = URIRef("urn:x")
    d.add((x, RDF.type, EX["facets-test/facets"]))
    d.add((x, EX[leaf], Literal(value, datatype=datatype)))
    return not run_pyshacl(d, shacl, tbox)


CASES = [
    # typedef chain: small (1..100) narrowed to min..10 | 50..max  ->  1..10 | 50..100
    ("a", 1, XSD.int, True), ("a", 10, XSD.int, True), ("a", 11, XSD.int, False), ("a", 49, XSD.int, False),
    ("a", 50, XSD.int, True), ("a", 100, XSD.int, True), ("a", 101, XSD.int, False), ("a", 0, XSD.int, False),
    # the leaf's own restriction on top of the chain: 5..8 | 55..60
    ("b", 5, XSD.int, True), ("b", 4, XSD.int, False), ("b", 9, XSD.int, False), ("b", 60, XSD.int, True),
    ("b", 61, XSD.int, False), ("b", 50, XSD.int, False),
    # length + pattern on a typedef
    ("c", "ab", XSD.string, True), ("c", "a", XSD.string, False), ("c", "abcde", XSD.string, False),
    ("c", "AB", XSD.string, False),
    # invert-match: must NOT match admin.*
    ("d", "user", XSD.string, True), ("d", "admin1", XSD.string, False), ("d", "xadmin", XSD.string, True),
    # bits: a set of bit names, space separated
    ("e", "", XSD.string, True), ("e", "up", XSD.string, True), ("e", "up down", XSD.string, True),
    ("e", "down up test-mode", XSD.string, True), ("e", "sideways", XSD.string, False),
    ("e", "up up", XSD.string, False), ("e", "down test-mode down", XSD.string, False),
    # bits restricted by a derived type (YANG 1.1): test-mode no longer allowed
    ("e2", "up down", XSD.string, True), ("e2", "test-mode", XSD.string, False),
    # decimal64 fraction-digits 2, range 0..max
    ("f", "1.5", XSD.decimal, True), ("f", "1.25", XSD.decimal, True), ("f", "1.255", XSD.decimal, False),
    ("f", "-1", XSD.decimal, False), ("f", "92233720368547758.07", XSD.decimal, True),
    ("f", "92233720368547758.08", XSD.decimal, False),
    # binary: length in octets 2 | 4..5 (base64)
    ("g", "AAA=", XSD.base64Binary, True), ("g", "AA==", XSD.base64Binary, False),
    ("g", "AAAA", XSD.base64Binary, False), ("g", "AAAAAA==", XSD.base64Binary, True),
    ("g", "AAAAAAA=", XSD.base64Binary, True), ("g", "AAAAAAAA", XSD.base64Binary, False),
    # single values in a range
    ("h", 1, XSD.unsignedByte, True), ("h", 2, XSD.unsignedByte, False), ("h", 3, XSD.unsignedByte, True),
    ("h", 8, XSD.unsignedByte, True), ("h", 10, XSD.unsignedByte, False),
    # length min..3 | 10..max
    ("i", "", XSD.string, True), ("i", "abc", XSD.string, True), ("i", "abcd", XSD.string, False),
    ("i", "abcdefghij", XSD.string, True),
    # union members keep their own restrictions
    ("u", 2, XSD.byte, True), ("u", 5, XSD.byte, False), ("u", "1.2", XSD.decimal, True),
    ("u", "1.25", XSD.decimal, False),
]


@pytest.mark.parametrize("leaf,value,datatype,ok", CASES, ids=[f"{c[0]}={c[1]!r}" for c in CASES])
def test_restriction(facets, leaf, value, datatype, ok):
    assert conforms(facets, leaf, value, datatype) is ok


def test_binary_is_base64():
    """RFC 7950 9.8: binary values are base64 encoded."""
    assert YANGTypeResolver.BUILTIN_TYPES["binary"] == XSD.base64Binary


@pytest.mark.parametrize("arg,bounds,decimal,expect", [
    ("1..4 | 10 | 20..max", (0, 255), False, [(1, 4), (10, 10), (20, 255)]),
    ("min..max", (-128, 127), False, [(-128, 127)]),
    ("-5..-1", None, False, [(-5, -1)]),
    ("0.5..1.25", None, True, [(Decimal("0.5"), Decimal("1.25"))]),
])
def test_parse_intervals(arg, bounds, decimal, expect):
    assert YangFacets.parse_intervals(arg, bounds, decimal) == expect


@pytest.mark.parametrize("arg,bounds", [("5..1", None), ("min..3", None), ("x..3", (0, 9))])
def test_parse_intervals_rejects(arg, bounds):
    with pytest.raises((ValueError, ArithmeticError)):
        YangFacets.parse_intervals(arg, bounds)


def test_intersect():
    assert YangFacets.intersect([(1, 10), (50, 100)], [(5, 60)]) == [(5, 10), (50, 60)]
    assert YangFacets.intersect([(1, 3)], [(5, 6)]) == []


def test_decimal64_bounds():
    lo, hi = YangFacets.value_bounds("decimal64", 2)
    assert (lo, hi) == (Decimal("-92233720368547758.08"), Decimal("92233720368547758.07"))
