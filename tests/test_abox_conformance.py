"""The ABox in data-sets/ conforms to the generated TBox and SHACL."""
import pytest
import rdflib
from rdflib.namespace import OWL, RDF, RDFS

from helpers import BASE_URI, DATA_FILES, REPO, SH, as_focus_query, must_when_constraints, run_pyshacl


@pytest.fixture(scope="module")
def per_file():
    from pyoxigraph import RdfFormat, Store
    out = {}
    for f in DATA_FILES:
        s = Store()
        s.load(path=str(REPO / "data-sets" / f), format=RdfFormat.TURTLE)
        out[f] = s
    return out


@pytest.mark.parametrize("fname", DATA_FILES)
def test_only_declared_terms(tbox, per_file, fname):
    """Classes, predicates and ontology-namespace IRI values used by the ABox exist in the TBox
    (ontology-namespace IRIs that the ABox itself describes are instances, not TBox terms)."""
    st = per_file[fname]
    known = lambda u: (rdflib.URIRef(u), None, None) in tbox
    subjects = {r[0].value for r in st.query("SELECT DISTINCT ?s WHERE { ?s ?p ?o FILTER(isIRI(?s)) }")}
    classes = [r[0].value for r in st.query("SELECT DISTINCT ?c WHERE { ?s a ?c }") if r[0].value.startswith(BASE_URI) and not known(r[0].value)]
    preds = [r[0].value for r in st.query("SELECT DISTINCT ?p WHERE { ?s ?p ?o }") if r[0].value.startswith(BASE_URI) and not known(r[0].value)]
    values = [r[0].value for r in st.query(f"SELECT DISTINCT ?o WHERE {{ ?s ?p ?o FILTER(isIRI(?o) && STRSTARTS(STR(?o), '{BASE_URI}')) }}")
              if not known(r[0].value) and r[0].value not in subjects]
    assert not (classes or preds or values), {"classes": classes[:5], "predicates": preds[:5], "values": values[:5]}


@pytest.mark.parametrize("fname", DATA_FILES)
def test_values_match_property_kind(tbox, per_file, fname):
    """IRIs only on ObjectProperties, literals only on DatatypeProperties."""
    bad = []
    q = "SELECT ?p (SUM(IF(isIRI(?o) || isBlank(?o), 1, 0)) AS ?i) (SUM(IF(isLiteral(?o), 1, 0)) AS ?l) WHERE { ?s ?p ?o } GROUP BY ?p"
    for p, i, lit in per_file[fname].query(q):
        u = rdflib.URIRef(p.value)
        obj, dt = (u, RDF.type, OWL.ObjectProperty) in tbox, (u, RDF.type, OWL.DatatypeProperty) in tbox
        if (obj or dt) and ((int(i.value) and not obj) or (int(lit.value) and not dt)):
            bad.append((p.value.rsplit("/", 1)[-1], int(i.value), int(lit.value)))
    assert not bad, bad


def test_identityref_values_satisfy_sh_class(shacl, abox_store):
    req = {}
    for ps, path in shacl.subject_objects(SH.path):
        for c in shacl.objects(ps, SH["class"]):
            if "/identity/" in str(c):
                req.setdefault(str(path), set()).add(str(c))
    bad, total = [], 0
    for prop, classes in req.items():
        for (v,) in abox_store.query(f"SELECT ?v WHERE {{ ?s <{prop}> ?v FILTER(isIRI(?v)) }}"):
            total += 1
            if not any(abox_store.query(f"ASK {{ <{v.value}> a/<{RDFS.subClassOf}>* <{c}> }}") for c in classes):
                bad.append((prop.rsplit("/", 1)[-1], v.value.rsplit("/", 1)[-1]))
    assert total > 0
    assert not bad, sorted(set(bad))[:20]


def test_must_when_constraints_hold(shacl, abox_store):
    bad = {}
    for c, e, owner, cls, q in must_when_constraints(shacl):
        hits = [r[0].value for r in abox_store.query(as_focus_query(q, cls))]
        if hits:
            bad[e[:80]] = hits[:3]
    assert not bad, bad


def test_list_keys_unique(shacl, abox_store):
    bad = {}
    for c, m in shacl.subject_objects(SH.message):
        if str(m).startswith("Duplicate key"):
            hits = [r[0].value for r in abox_store.query(str(shacl.value(c, SH.select)).replace("$this", "?this"))]
            if hits:
                bad[str(m)] = hits[:3]
    assert not bad, bad


def test_layer2_data_fully_conforms(pyshacl_shapes, tbox):
    """layer2_network_service.ttls (no RDF-star, so rdflib/pyshacl can read it) has no SHACL results."""
    data = rdflib.Graph().parse(REPO / "data-sets" / "layer2_network_service.ttls")
    results = run_pyshacl(data, pyshacl_shapes, tbox)
    assert not results, results[:10]
