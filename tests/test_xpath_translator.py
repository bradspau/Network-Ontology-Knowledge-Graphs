"""YANG must/when XPath -> SPARQL (yang4owl.XPathToSparql).

Behaviour: the synthetic xpath-test.yang puts one must on each leaf, covering the XPath 1.0 grammar, the core
function library and the YANG 1.1 functions (RFC 7950 section 10); each is validated with pyshacl on a value
that satisfies it and one that doesn't. Unit tests drive the translator through a small fake schema."""
import sys

import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, XSD
from rdflib.plugins.sparql import prepareQuery

from conftest import convert_fixture
from helpers import EX, REPO, run_pyshacl

sys.path.insert(0, str(REPO))
from yang4owl import XNode, XPathEnv, XPathToSparql  # noqa: E402

M = "xpath-test"
SYS = EX[f"{M}/sys"]
S = URIRef("urn:test:sys")
STR, INT = XSD.string, XSD.int


@pytest.fixture(scope="module")
def xpath(fixture_root, tmp_path_factory):
    tbox, shacl = convert_fixture(fixture_root, tmp_path_factory.mktemp("xpath"), f"{M}.yang")
    return tbox, shacl


def lit(v, dt=STR):
    return Literal(v, datatype=dt)


def srv(g, ident, port):
    e = URIRef(f"urn:test:srv-{ident}")
    g.add((S, EX[f"{M}/sys/hasSrv"], e)); g.add((e, RDF.type, EX[f"{M}/sys/srv"]))
    g.add((e, EX.id, lit(ident))); g.add((e, EX.port, Literal(port, datatype=XSD.unsignedShort)))
    return e


def enum(v):
    return EX[f"types/{M}/state/{v}"]


# (case id, {leaf: value or [values]}, extra builder or None, conforms?)
CASES = [
    ("string-length/starts-with ok", {"name": lit("r1")}, None, True),
    ("string-length too long", {"name": lit("r12345678")}, None, False),
    ("starts-with fails", {"name": lit("x1")}, None, False),
    ("re-match ok", {"code": lit("AB12")}, None, True),
    ("re-match is anchored", {"code": lit("AB12x")}, None, False),
    ("translate ok", {"code2": lit("aBc")}, None, True),
    ("translate fails", {"code2": lit("abd")}, None, False),
    ("substring-before/after ok", {"pre": lit("ab-cd")}, None, True),
    ("substring-after fails", {"pre": lit("ab-ce")}, None, False),
    ("substring ok", {"sub": lit("abcde")}, None, True),
    ("substring fails", {"sub": lit("abxde")}, None, False),
    ("normalize-space ok", {"spaced": lit("  a   b ")}, None, True),
    ("normalize-space fails", {"spaced": lit("ab")}, None, False),
    ("concat ok", {"name": lit("r1"), "code": lit("AB12"), "cat": lit("r1-AB12")}, None, True),
    ("concat fails", {"name": lit("r1"), "code": lit("AB12"), "cat": lit("r1-AB13")}, None, False),
    ("+ and mod ok", {"low": lit(1, INT), "high": lit(3, INT)}, None, True),
    ("mod fails", {"low": lit(1, INT), "high": lit(4, INT)}, None, False),
    ("> fails", {"low": lit(1, INT), "high": lit(2, INT)}, None, False),
    ("div/floor/ceiling ok", {"ratio": lit(7, INT)}, None, True),
    ("div/floor fails", {"ratio": lit(9, INT)}, None, False),
    ("unary minus ok", {"neg": lit(5, INT)}, None, True),
    ("unary minus fails", {"neg": lit(-5, INT)}, None, False),
    ("enum-value explicit", {"state": enum("up")}, None, True),
    ("enum-value assigned after explicit", {"state": enum("testing")}, None, True),
    ("enum-value first is 0", {"state": enum("down")}, None, False),
    ("bit-is-set ok", {"flags": lit("a b")}, None, True),
    ("bit-is-set fails", {"flags": lit("a")}, None, False),
    ("count in range", {"tag": [lit("t1"), lit("t2")], "tagcheck": lit("x")}, None, True),
    ("count too low", {"tag": [lit("t1")], "tagcheck": lit("x")}, None, False),
    ("count too high", {"tag": [lit(f"t{i}") for i in range(4)], "tagcheck": lit("x")}, None, False),
    ("node-set = value is existential", {"tag": [lit("t1"), lit("t2")], "anytag": lit("t2")}, None, True),
    ("no node matches", {"tag": [lit("t1"), lit("t2")], "anytag": lit("t3")}, None, False),
    ("not(node-set = value) ok", {"tag": [lit("t1")], "notag": lit("z")}, None, True),
    ("not(node-set = value) fails", {"tag": [lit("t1"), lit("x")], "notag": lit("z")}, None, False),
    ("local-name/name", {"ln": lit("q")}, None, True),
    ("deref ok", {}, lambda g: (srv(g, "a", 80), g.add((S, EX.pick, URIRef("urn:test:srv-a")))), True),
    ("deref fails", {}, lambda g: (srv(g, "a", 80), srv(g, "b", 81), g.add((S, EX.pick, URIRef("urn:test:srv-b")))), False),
    ("predicate ok", {"any-srv": lit("a")}, lambda g: (srv(g, "a", 80), srv(g, "b", 81)), True),
    ("predicate fails", {"any-srv": lit("b")}, lambda g: (srv(g, "a", 80), srv(g, "b", 81)), False),
    ("absolute path ok", {"name": lit("r1"), "abs": lit("q")}, None, True),
    ("absolute path fails", {"name": lit("r2"), "abs": lit("q")}, None, False),
    ("ancestor axis ok", {"name": lit("r1"), "anc": lit("q")}, None, True),
    ("ancestor axis fails", {"anc": lit("q")}, None, False),
    ("union count ok", {"low": lit(1, INT), "high": lit(3, INT), "u": lit("q")}, None, True),
    ("union count fails", {"low": lit(1, INT), "u": lit("q")}, None, False),
    ("boolean = 'true'", {"flag": Literal(True)}, None, True),
    ("boolean(node-set)", {"flag": Literal(False), "neg": lit(5, INT)}, None, True),
    ("boolean fails", {"flag": Literal(False)}, None, False),
    ("number() ok", {"num": lit("42")}, None, True),
    ("number() fails", {"num": lit("41")}, None, False),
]


@pytest.mark.parametrize("label,leaves,extra,ok", CASES, ids=[c[0] for c in CASES])
def test_must_behaviour(xpath, label, leaves, extra, ok):
    tbox, shacl = xpath
    g = rdflib.Graph()
    g.add((S, RDF.type, SYS))
    for leaf, v in leaves.items():
        for x in (v if isinstance(v, list) else [v]):
            g.add((S, EX[leaf], x))
    if extra:
        extra(g)
    results = [r for r in run_pyshacl(g, shacl, tbox) if "must" in r[2]]
    assert (not results) is ok, results


def test_fixture_fully_translated(fixture_root, tmp_path):
    from conftest import run_converter
    _, _, log = run_converter(["--only", f"{M}.yang"], tmp_path, M, yang_root=fixture_root)
    assert "kept as annotations: 0" in log


# ------------------------------------------------------------------ unit tests with a fake schema

class FakeEnv(XPathEnv):
    """Class 'c' with leaves a, b, type (identity-valued) and child list 'item' (leaf id); parent 'top'."""
    enum_value_prop = "urn:p:enumValue"
    LEAVES = {"a": "urn:p:a", "b": "urn:p:b", "type": "urn:p:type", "id": "urn:p:id"}

    def child(self, cpath, name, prefix):
        if cpath == "c" and name == "item":
            return ("down", "urn:l:item", "c/item")
        if cpath == "top" and name == "c":
            return ("down", "urn:l:c", "c")
        if cpath in ("c", "c/item") and name in self.LEAVES:
            return ("leaf", self.LEAVES[name], cpath)
        return None

    def parent(self, cpath):
        return {"c": ("urn:l:c", "top"), "c/item": ("urn:l:item", "c")}.get(cpath)

    def root(self, prefix, name):
        return ("urn:c:top", "top") if name == "top" else None

    def name_of(self, cpath):
        return cpath.rsplit("/", 1)[-1]

    def identity(self, name):
        return f"urn:id:{name.split(':')[-1]}"

    def is_object(self, prop):
        return prop == "urn:p:type"


def tr(expr, leaf=True):
    ctx = XNode("?cur", "$this", "c", True, "urn:p:a", "a") if leaf else XNode("$this", None, "c", name="c")
    return XPathToSparql(expr, FakeEnv(), ctx).translate()


def parses(cond):
    prepareQuery(f"SELECT ?this WHERE {{ ?this <urn:p:x> ?cur . FILTER({cond.replace('$this', '?this')}) }}")
    return True


@pytest.mark.parametrize("expr,fragments", [
    ("derived-from-or-self(../type, 'x:fiber')", ["<urn:p:type>", "subClassOf>*", "<urn:id:fiber>"]),
    ("derived-from(../type, 'fiber')", ["subClassOf>+"]),
    ("../type = 'x:fiber'", ["= <urn:id:fiber>", "rdf-schema#label"]),     # identity / enum aware
    ("not(../b)", ["!(EXISTS", "<urn:p:b>"]),
    ("count(../b) < 2", ["!(EXISTS", "!="]),
    (". <= ../b", ["?cur", "<urn:p:b>", "<="]),
    ("current()/../item[id = current()]/id", ["<urn:l:item>", "<urn:p:id>", "FILTER("]),
    ("/top/c", ["a <urn:c:top>"]),
    ("../a = 'x' and not(../b) or ../type = 'a'", ["&&", "||"]),
    ("ancestor::top", ["<urn:l:c>"]),
    ("2 * 3 - 1 = 5", ["*", "-"]),
    ("7 mod 3 = 1", ["integer>"]),
])
def test_translates(expr, fragments):
    out = tr(expr)
    for f in fragments:
        assert f in out, f"{f!r} not in {out}"
    assert parses(out)
    assert "BIND(?cur" not in out and "BIND($this" not in out, "outer variables must not be BIND-ed inside EXISTS"


def test_container_context():
    out = tr("item/id = 'x' and ../c", leaf=False)
    assert "$this <urn:l:item>" in out and "<urn:l:c> $this" in out and parses(out)


@pytest.mark.parametrize("expr", [
    "sum(../b) > 1",                  # needs an aggregate
    "../item[1]",                     # positional predicate
    "position() = 1",
    "$var = 1",                       # variables
    "descendant::id",                 # descendant axis
    "../unknown",                     # name not in the schema
    "count(../b) > ../a",             # count() against a non-constant
    "frobnicate(.)",                  # unknown function
])
def test_unsupported_raises(expr):
    with pytest.raises(XPathToSparql.Unsupported):
        tr(expr)


@pytest.mark.parametrize("expr,tokens", [
    ("a-b", [("name", "a-b")]),                                     # '-' inside a name
    ("a - b", [("name", "a"), ("op", "-"), ("name", "b")]),
    ("../x div 2", [("sym", ".."), ("op", "/"), ("name", "x"), ("op", "div"), ("num", "2")]),
    ("and", [("name", "and")]),                                     # a name where an operand starts
    ("* * *", [("sym", "*"), ("op", "*"), ("sym", "*")]),           # wildcard, multiply, wildcard
])
def test_lexer_disambiguation(expr, tokens):
    assert XPathToSparql(expr, FakeEnv(), XNode("$this", None, "c")).toks == tokens
