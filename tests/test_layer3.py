"""A partial --layer 3 run (common + layers 1..3) is a self-contained, consistent slice of the combined TBox."""
import pytest
import rdflib
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.plugins.sparql import prepareQuery

from conftest import run_converter
from helpers import (BASE_URI, DATA_FILES, EX, REPO, SH, as_focus_query, load_shapes_for_pyshacl, local,
                     must_when_constraints, run_pyshacl, undefined_refs)

LAYER_DIRS = ["common", "layer1-physical", "layer2-topology", "layer3-network-service"]


@pytest.fixture(scope="module")
def layer3(tmp_path_factory):
    ttl, shacl, log = run_converter(["--layer", "3"], tmp_path_factory.mktemp("layer3"), "layer3")
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl), ttl, log


@pytest.fixture(scope="module")
def l3_tbox(layer3):
    return layer3[0]


@pytest.fixture(scope="module")
def l3_shacl(layer3):
    return layer3[1]


def modules_in(g: rdflib.Graph):
    """Path segments of ontology-namespace URIs (URIs are <kind>/<module>/...)."""
    return {seg for t in g for u in t if isinstance(u, rdflib.URIRef) and str(u).startswith(BASE_URI)
            for seg in str(u)[len(BASE_URI) + 1:].split("/")}


def module_names(dirs):
    return {f.name.split("@")[0].removesuffix(".yang") for d in dirs for f in (REPO / "yang" / d).glob("*.yang")}


def test_clean_log(layer3):
    log = layer3[3]
    assert "Leafref unresolved: 0" in log
    assert "kept as annotations: 0" in log
    assert not [line for line in log.splitlines() if " - WARNING - " in line or " - ERROR - " in line]


def test_covers_same_modules_as_combined(l3_tbox, tbox):
    """Every layer<=3 module that contributes terms to the combined TBox contributes to the layer-3 one."""
    expected = module_names(LAYER_DIRS) & modules_in(tbox)
    assert expected, "no layer<=3 modules found in the combined TBox"
    assert not sorted(expected - modules_in(l3_tbox))


def test_no_layer4_terms(l3_tbox):
    layer4 = module_names(["layer4-customer-service"])
    assert not sorted(layer4 & modules_in(l3_tbox))


def test_no_undefined_references(l3_tbox):
    missing = undefined_refs(l3_tbox, (RDFS.subClassOf, RDFS.range, RDFS.domain, RDF.type))
    assert not missing, [local(m) for m in missing[:20]]


def test_must_when_all_translated(l3_tbox):
    assert not list(l3_tbox.subject_objects(EX.yangMust))
    assert not list(l3_tbox.subject_objects(EX.yangWhen))


def _generated_shared(u):
    return "sharedDomain" in str(u) or "sharedRange" in str(u)


@pytest.mark.parametrize("kind", [OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.NamedIndividual], ids=local)
def test_terms_subset_of_combined(l3_tbox, tbox, kind):
    """Same terms with the same kind as the combined TBox (generated shared superclasses may differ)."""
    extra = {t for t in l3_tbox.subjects(RDF.type, kind) if not _generated_shared(t)} - set(tbox.subjects(RDF.type, kind))
    assert not extra, sorted(local(t) for t in extra)[:20]


def test_subclass_axioms_subset_of_combined(l3_tbox, tbox):
    extra = [(local(s), local(o)) for s, o in l3_tbox.subject_objects(RDFS.subClassOf)
             if isinstance(o, rdflib.URIRef) and not (_generated_shared(s) or _generated_shared(o))
             and (s, RDFS.subClassOf, o) not in tbox]
    assert not extra, extra[:20]


def test_shacl_references_resolve(l3_tbox, l3_shacl):
    cls = lambda c: (c, RDF.type, OWL.Class) in l3_tbox
    prop = lambda p: (p, RDF.type, OWL.ObjectProperty) in l3_tbox or (p, RDF.type, OWL.DatatypeProperty) in l3_tbox
    bad_t = [local(c) for c in set(l3_shacl.objects(None, SH.targetClass)) if not cls(c)]
    bad_c = [local(c) for c in set(l3_shacl.objects(None, SH["class"])) if str(c).startswith(BASE_URI) and not cls(c)]
    bad_p = [local(p) for p in set(l3_shacl.objects(None, SH.path))
             if isinstance(p, rdflib.URIRef) and str(p).startswith(BASE_URI) and not prop(p)]
    assert not (bad_t or bad_c or bad_p), {"targetClass": bad_t[:10], "class": bad_c[:10], "path": bad_p[:10]}


def test_shacl_sparql_parses_and_loads(l3_shacl):
    for _, q in l3_shacl.subject_objects(SH.select):
        prepareQuery(str(q).replace("$this", "?this"))
    from pyshacl import validate
    validate(rdflib.Graph(), shacl_graph=load_shapes_for_pyshacl(l3_shacl), inference="none")


@pytest.fixture(scope="module")
def l3_abox_store(layer3):
    from pyoxigraph import RdfFormat, Store
    store = Store()
    store.load(path=str(layer3[2]), format=RdfFormat.TURTLE)
    for f in DATA_FILES:
        store.load(path=str(REPO / "data-sets" / f), format=RdfFormat.TURTLE)
    return store


def test_abox_must_when_hold(l3_shacl, l3_abox_store):
    constraints = must_when_constraints(l3_shacl)
    assert constraints
    bad = {}
    for _, e, _, cls, q in constraints:
        hits = [r[0].value for r in l3_abox_store.query(as_focus_query(q, cls))]
        if hits:
            bad[e[:80]] = hits[:3]
    assert not bad, bad


def test_abox_list_keys_unique(l3_shacl, l3_abox_store):
    bad = {}
    for c, m in l3_shacl.subject_objects(SH.message):
        if str(m).startswith("Duplicate key"):
            hits = [r[0].value for r in l3_abox_store.query(str(l3_shacl.value(c, SH.select)).replace("$this", "?this"))]
            if hits:
                bad[str(m)] = hits[:3]
    assert not bad, bad


def test_layer2_data_conforms(l3_tbox, l3_shacl):
    data = rdflib.Graph().parse(REPO / "data-sets" / "layer2_network_service.ttls")
    results = run_pyshacl(data, load_shapes_for_pyshacl(l3_shacl), l3_tbox)
    assert not results, results[:10]
