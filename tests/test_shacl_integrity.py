"""Static checks on the generated SHACL."""
import re

import rdflib
from rdflib import URIRef
from rdflib.namespace import RDF
from rdflib.plugins.sparql import prepareQuery

from helpers import BASE_URI, EX, SH, run_pyshacl


def test_property_shapes_have_no_conflicting_constraints(shacl):
    """Property shapes are per class (<class>/shape.<prop>), so leaves sharing a name don't merge constraints."""
    bad = [(str(s), shacl.qname(p)) for s, _ in shacl.subject_objects(SH.path)
           for p in (SH.datatype, SH["class"], SH.nodeKind, SH.minInclusive, SH.maxInclusive)
           if len(set(shacl.objects(s, p))) > 1]
    assert not bad, bad[:20]


def test_named_property_shapes_belong_to_one_nodeshape(shacl):
    refs = {}
    for ns, ps in shacl.subject_objects(SH.property):
        if isinstance(ps, URIRef):
            refs.setdefault(ps, set()).add(ns)
    shared = [str(ps) for ps, owners in refs.items() if len(owners) > 1]
    assert not shared, shared[:10]


def test_patterns_are_anchored(shacl):
    """YANG patterns match the whole value; sh:pattern matches substrings unless anchored."""
    bad = [str(o) for o in shacl.objects(None, SH.pattern) if not (str(o).startswith("^(?:") and str(o).endswith(")$"))]
    assert not bad, bad[:5]


def test_no_dangling_references(shacl, tbox):
    nodes = [o for o in set(shacl.objects(None, SH.node)) if (o, RDF.type, SH.NodeShape) not in shacl]
    classes = [o for o in set(shacl.objects(None, SH["class"])) if (o, None, None) not in tbox]
    assert not nodes, f"dangling sh:node {nodes[:5]}"
    assert not classes, f"sh:class not in TBox {classes[:5]}"


def test_no_invalid_must_when_triples(shacl):
    """must/when used to be written as sh:condition (not SHACL) / sh:deactivated with XPath strings."""
    assert not list(shacl.triples((None, SH.condition, None)))
    assert not list(shacl.triples((None, SH.deactivated, None)))


def test_all_must_when_translated(shacl, combined_log):
    """Every must/when in the converted modules is an enforced sh:sparql constraint (none left as annotations)."""
    m = re.search(r"must/when translated to SHACL SPARQL: (\d+); kept as annotations: (\d+)", combined_log)
    assert m, "no must/when summary in the conversion log"
    assert int(m.group(2)) == 0, f"{m.group(2)} must/when kept as annotations"
    assert not list(shacl.subject_objects(EX.yangMust)) and not list(shacl.subject_objects(EX.yangWhen))


def test_sparql_constraints_parse_and_reference_existing_terms(shacl, tbox):
    """Every sh:select parses, and every ontology IRI it mentions exists in the TBox."""
    missing, bad = set(), []
    for c in shacl.subjects(RDF.type, SH.SPARQLConstraint):
        q = str(shacl.value(c, SH.select))
        try:
            prepareQuery(q.replace("$this", "?this"))
        except Exception as e:  # noqa: BLE001 - report any parse failure
            bad.append((q[:120], str(e)[:80]))
        for iri in re.findall(rf"<({re.escape(BASE_URI)}/[^>]+)>", q):
            if (URIRef(iri), None, None) not in tbox:
                missing.add(iri)
    assert not bad, bad[:3]
    assert not missing, sorted(missing)[:10]


def test_key_shapes_use_declared_properties(shacl, tbox):
    """'List key ... is required' shapes point at real leaf properties (used to be undeclared <list>/<key>)."""
    paths = [shacl.value(ps, SH.path) for ps, m in shacl.subject_objects(SH.message) if str(m).startswith("List key")]
    assert paths, "no key shapes"
    assert all((p, None, None) in tbox for p in paths), [str(p) for p in paths if (p, None, None) not in tbox][:5]


def test_key_uniqueness_is_scoped_to_parent(shacl):
    for c, m in shacl.subject_objects(SH.message):
        if str(m).startswith("Duplicate key"):
            q = str(shacl.value(c, SH.select))
            assert "?parent" in q, f"global key uniqueness: {q[:200]}"


def test_every_nodeshape_loads_in_pyshacl(pyshacl_shapes, tbox, shape_targets):
    """Evaluate each class's shapes on a bare instance: no constraint may fail to load (e.g. two sh:datatype)."""
    errors = []
    for cls in shape_targets:
        d = rdflib.Graph()
        d.add((URIRef("urn:test:x"), RDF.type, cls))
        try:
            run_pyshacl(d, pyshacl_shapes, tbox)
        except Exception as e:  # noqa: BLE001 - any load/eval failure is the finding
            errors.append((str(cls), type(e).__name__, str(e).splitlines()[0][:100]))
    assert not errors, errors[:5]
