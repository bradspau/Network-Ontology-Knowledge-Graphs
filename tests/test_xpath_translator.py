"""Unit tests for yang4owl.XPathToSparql (YANG must/when XPath -> SPARQL boolean expression)."""
import sys

import pytest
from rdflib.plugins.sparql import prepareQuery

from helpers import REPO

sys.path.insert(0, str(REPO))
from yang4owl import XPathToSparql  # noqa: E402

SIB = {"lag": "urn:p:lag", "pop": "urn:p:pop", "type": "urn:p:type", "parent": "urn:p:parent", "upper-port": "urn:p:upper"}


def tr(expr, has_current=True, resolver=None):
    return XPathToSparql(expr, "$this", SIB.get, lambda i: f"urn:id:{i.split(':')[-1]}", has_current, resolver).translate()


def parses(cond):
    prepareQuery(f"SELECT ?this WHERE {{ ?this <urn:p:x> ?cur . FILTER({cond.replace('$this', '?this')}) }}")
    return True


@pytest.mark.parametrize("expr,fragments", [
    ("derived-from-or-self(../type, 'x:fiber')", ["<urn:p:type>", "subClassOf>*", "<urn:id:fiber>"]),
    ("derived-from(../type, 'fiber')", ["subClassOf>+"]),
    ("../lag = 'true'", ['STR(', '"true"']),
    ("not(../pop)", ["!(EXISTS", "<urn:p:pop>"]),
    ("(../pop)", ["EXISTS", "<urn:p:pop>"]),
    ("count(../parent) < 2", ["NOT EXISTS", "!="]),
    (". <= ../upper-port", ["?cur <=", "<urn:p:upper>"]),
    ("current() < ../upper-port", ["?cur <"]),
    ("not(derived-from-or-self(current(), 'l3vpn'))", ["?cur <http://www.w3.org/2000/01/rdf-schema#subClassOf>*"]),
    ("../lag = 'true' and not(../pop) or ../type = 'a'", ["&&", "||"]),
])
def test_translates(expr, fragments):
    out = tr(expr)
    for f in fragments:
        assert f in out, f"{f!r} not in {out}"
    assert parses(out)
    assert "BIND(" not in out, "outer variables must not be BIND-ed inside EXISTS (rdflib doesn't substitute them)"


@pytest.mark.parametrize("expr", [
    "../../x = 'a'",                  # multi-level path without a resolver
    "/abs:path/x",                    # absolute path without a resolver
    "../unknown",                     # sibling not found
    "starts-with(../type, 'a')",      # unsupported function
    "count(../parent) > 5",           # only count(...) < N (N <= 3)
])
def test_unsupported_raises(expr):
    with pytest.raises(XPathToSparql.Unsupported):
        tr(expr)


def test_current_needs_a_leaf_context():
    with pytest.raises(XPathToSparql.Unsupported):
        tr("current() < ../upper-port", has_current=False)


def test_resolver_paths():
    """Multi-step and absolute paths go through the class-tree resolver."""
    hops = {"../../nw:network-types/l2t:l2-topology": [("up", "urn:l:node"), ("up", "urn:l:net"), ("down", "urn:l:types"), ("down", "urn:l:l2")],
            "/nw:networks/nw:network": [("root", "urn:c:networks"), ("down", "urn:l:network")]}
    out = tr("../../nw:network-types/l2t:l2-topology", has_current=False, resolver=hops.get)
    assert "<urn:l:node> $this" in out and "<urn:l:l2>" in out and parses(out)
    out = tr("/nw:networks/nw:network", has_current=False, resolver=hops.get)
    assert "a <urn:c:networks>" in out and parses(out)
    with pytest.raises(XPathToSparql.Unsupported):
        tr("../x/y", has_current=False, resolver=lambda p: None)
