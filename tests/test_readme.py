"""README SPARQL examples run against the generated TBox + ABox and give their documented results."""
import re

import pytest

from helpers import DATA_FILES, REPO, local, readme_sparql_blocks

# Runnable examples declare their prefixes; illustrative fragments (e.g. the 'naive converter' snippet) don't.
BLOCKS = [b for b in readme_sparql_blocks() if re.search(r"^\s*PREFIX\b", b[2], re.M | re.I) and "SELECT" in b[2].upper()]

# Known: the README query uses two separate << >> patterns. Stardog (edge properties) joins them on the
# triple; RDF 1.2 engines such as pyoxigraph give each annotation block its own reifier, so links with
# several cables multiply rows (ONT_1: 913 m / 18 hops instead of 283 / 6). Not a converter issue.
RDF12_REIFIER_DIFF = "All ONT upstream hops and cable length"


@pytest.fixture(scope="module")
def store(generated):
    """TBox in ietf:tbox and the main ABox in ietf:abox (README loading instructions)."""
    from pyoxigraph import NamedNode, RdfFormat, Store
    s = Store()
    s.load(path=str(generated["combined"][0]), format=RdfFormat.TURTLE, to_graph=NamedNode("ietf:tbox"))
    s.load(path=str(REPO / "data-sets" / DATA_FILES[0]), format=RdfFormat.TURTLE, to_graph=NamedNode("ietf:abox"))
    return s


@pytest.mark.parametrize("line,heading,query,expected", BLOCKS, ids=[f"README:{b[0]}" for b in BLOCKS])
def test_readme_query(store, line, heading, query, expected):
    if heading.startswith(RDF12_REIFIER_DIFF):
        pytest.xfail("README query relies on Stardog edge-property semantics (two << >> patterns)")
    q = query.replace("ietf:topology:", "ietf:")          # README mixes the two graph-name schemes
    rows = list(store.query(q))
    assert rows, f"{heading}: no results"
    if expected:
        header, want = expected[0], expected[1:]
        got = sorted(tuple(local(getattr(r[v], "value", "")) if r[v] is not None else "" for v in header) for r in rows)
        want = sorted(tuple(local(c) for c in row) for row in want)
        assert got == want, f"{heading}: rows differ\n got {got[:5]}\nwant {want[:5]}"


def test_readme_cross_layer_queries_keep_their_results(store):
    """The cross-layer queries have no expected-output block; pin their current row counts."""
    expected = {"Which customer service does an ONT belong to": 1,
                "What VPN services and physical cables serve a given customer service": 8,
                "Are there any ONTs whose E-TREE VPN node has no physical cable": 2}
    for _, heading, query, _ in readme_sparql_blocks():
        for k, n in expected.items():
            if heading.startswith(k):
                assert len(list(store.query(query))) == n, heading
