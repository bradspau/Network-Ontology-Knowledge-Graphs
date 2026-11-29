"""The committed outputs are exactly what the converter produces, and the README documents them."""
import re

import pytest
import rdflib
from rdflib import BNode
from rdflib.namespace import RDFS
from rdflib.compare import graph_diff, to_isomorphic

from conftest import OUTPUTS
from helpers import REPO


def _diff_summary(a, b):
    _, only_a, only_b = graph_diff(to_isomorphic(a), to_isomorphic(b))
    sample = lambda g: [f"{s.n3()} {p.n3()} {o.n3()}"[:160] for s, p, o in list(g)[:5]]
    return f"committed-only {len(only_a)}: {sample(only_a)}\ngenerated-only {len(only_b)}: {sample(only_b)}"


@pytest.mark.parametrize("name", OUTPUTS)
@pytest.mark.parametrize("ext", ["ttl", "shacl"])
def test_committed_output_is_reproduced(generated, name, ext):
    """Regenerate and compare as RDF graphs (SHACL blank-node ids differ run to run, so not as text)."""
    base = OUTPUTS[name][1]
    committed = rdflib.Graph().parse(REPO / "output" / f"{base}.{ext}")
    fresh = rdflib.Graph().parse(generated[name][0 if ext == "ttl" else 1])
    assert to_isomorphic(committed) == to_isomorphic(fresh), \
        f"output/{base}.{ext} is stale; regenerate it.\n" + _diff_summary(committed, fresh)


def test_simap_ontology_copy_matches_topology():
    """output/simap-ontology-python.ttl is documented as the same graph as the SIMAP topology TBox."""
    a = rdflib.Graph().parse(REPO / "output" / "simap-ontology-python.ttl")
    b = rdflib.Graph().parse(REPO / "output" / "ietf-simap-topology-04-python2.ttl")
    assert to_isomorphic(a) == to_isomorphic(b)


def test_combined_simap_is_union_of_simap_modules(generated):
    """README: the combined SIMAP TBox is the union of the topology and features TBoxes (non-blank triples),
    except the generated sharedDomain: superclass comments, which count the classes of both modules."""
    def triples(name):
        g = rdflib.Graph().parse(generated[name][0])
        return {t for t in g if not any(isinstance(x, BNode) for x in t)
                and not (t[1] == RDFS.comment and "/shared-domain/" in str(t[0]))}
    union = triples("simap-topology") | triples("simap-features")
    combined = triples("simap")
    assert combined == union, (sorted(combined - union)[:5], sorted(union - combined)[:5])


def test_readme_current_outputs_counts(generated):
    """README 'Current outputs' triple counts match the generated outputs."""
    readme = (REPO / "README.md").read_text()
    for name, (_, base, _) in OUTPUTS.items():
        m = re.search(rf"\| `{re.escape(base)}\.\*` \|[^|]*\| ([\d,]+) / ([\d,]+) \|", readme)
        assert m, f"README has no 'Current outputs' row for {base}"
        ttl, shacl = (int(x.replace(",", "")) for x in m.groups())
        got_ttl = len(rdflib.Graph().parse(generated[name][0]))
        got_shacl = len(rdflib.Graph().parse(generated[name][1]))
        assert (ttl, shacl) == (got_ttl, got_shacl), f"{base}: README {ttl}/{shacl}, generated {got_ttl}/{got_shacl}"


@pytest.mark.parametrize("name", OUTPUTS)
def test_conversion_log_is_clean(generated, name):
    """No warnings/errors, no unresolved leafrefs, no augment targets created bare, no inferred-module guesses."""
    log = generated[name][2]
    bad = [l for l in log.splitlines() if re.search(r" - (WARNING|ERROR) - |Traceback", l)]
    assert not bad, "\n".join(bad[:20])
    m = re.search(r"Leafref unresolved: (\d+)", log)
    assert m and m.group(1) == "0", "unresolved leafrefs"
