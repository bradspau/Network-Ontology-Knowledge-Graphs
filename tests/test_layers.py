"""A partial --layer N run (common + layers 1..N) is a self-contained, consistent slice of the combined TBox."""
import pytest
import rdflib
from rdflib.compare import graph_diff, to_isomorphic
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.plugins.sparql import prepareQuery

from conftest import run_converter
from helpers import (BASE_URI, DATA_FILES, EX, REPO, SH, as_focus_query, load_shapes_for_pyshacl, local,
                     must_when_constraints, run_pyshacl, undefined_refs)

LAYER_DIRS = sorted(d.name for d in (REPO / "yang").iterdir() if d.is_dir() and d.name.startswith("layer"))
LAYERS = list(range(1, len(LAYER_DIRS) + 1))


@pytest.fixture(scope="module", params=LAYERS, ids=lambda n: f"layer{n}")
def layer(request, tmp_path_factory):
    """(tbox, shacl, ttl path, log, N) for a --layer N run."""
    n = request.param
    ttl, shacl, log = run_converter(["--layer", str(n)], tmp_path_factory.mktemp(f"layer{n}"), f"layer{n}")
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl), ttl, log, n


def included(n):
    return ["common"] + LAYER_DIRS[:n]


def excluded(n):
    return LAYER_DIRS[n:]


@pytest.fixture(scope="module")
def lyr_tbox(layer):
    return layer[0]


@pytest.fixture(scope="module")
def lyr_shacl(layer):
    return layer[1]


def modules_in(g: rdflib.Graph):
    """Path segments of ontology-namespace URIs (URIs are <kind>/<module>/...)."""
    return {seg for t in g for u in t if isinstance(u, rdflib.URIRef) and str(u).startswith(BASE_URI)
            for seg in str(u)[len(BASE_URI) + 1:].split("/")}


def module_names(dirs):
    return {f.name.split("@")[0].removesuffix(".yang") for d in dirs for f in (REPO / "yang" / d).glob("*.yang")}


def test_clean_log(layer):
    log = layer[3]
    assert "Leafref unresolved: 0" in log
    assert "kept as annotations: 0" in log
    assert not [line for line in log.splitlines() if " - WARNING - " in line or " - ERROR - " in line]


def test_covers_same_modules_as_combined(layer, lyr_tbox, tbox):
    """Every layer<=N module that contributes terms to the combined TBox contributes to the layer-N one."""
    expected = module_names(included(layer[4])) & modules_in(tbox)
    assert expected, "no layer<=N modules found in the combined TBox"
    assert not sorted(expected - modules_in(lyr_tbox))


def test_no_higher_layer_terms(layer, lyr_tbox):
    """No module that lives only in a layer above N contributes terms."""
    higher = module_names(excluded(layer[4])) - module_names(included(layer[4]))
    assert higher or layer[4] == LAYERS[-1]
    assert not sorted(higher & modules_in(lyr_tbox))


def test_no_undefined_references(lyr_tbox):
    missing = undefined_refs(lyr_tbox, (RDFS.subClassOf, RDFS.range, RDFS.domain, RDF.type))
    assert not missing, [local(m) for m in missing[:20]]


def test_must_when_all_translated(lyr_tbox):
    assert not list(lyr_tbox.subject_objects(EX.yangMust))
    assert not list(lyr_tbox.subject_objects(EX.yangWhen))


def _generated_shared(u):
    return "sharedDomain" in str(u) or "sharedRange" in str(u)


@pytest.mark.parametrize("kind", [OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.NamedIndividual], ids=local)
def test_terms_subset_of_combined(lyr_tbox, tbox, kind):
    """Same terms with the same kind as the combined TBox (generated shared superclasses may differ)."""
    extra = {t for t in lyr_tbox.subjects(RDF.type, kind) if not _generated_shared(t)} - set(tbox.subjects(RDF.type, kind))
    assert not extra, sorted(local(t) for t in extra)[:20]


def test_subclass_axioms_subset_of_combined(lyr_tbox, tbox):
    extra = [(local(s), local(o)) for s, o in lyr_tbox.subject_objects(RDFS.subClassOf)
             if isinstance(o, rdflib.URIRef) and not (_generated_shared(s) or _generated_shared(o))
             and (s, RDFS.subClassOf, o) not in tbox]
    assert not extra, extra[:20]


def test_shacl_references_resolve(lyr_tbox, lyr_shacl):
    cls = lambda c: (c, RDF.type, OWL.Class) in lyr_tbox
    prop = lambda p: (p, RDF.type, OWL.ObjectProperty) in lyr_tbox or (p, RDF.type, OWL.DatatypeProperty) in lyr_tbox
    bad_t = [local(c) for c in set(lyr_shacl.objects(None, SH.targetClass)) if not cls(c)]
    bad_c = [local(c) for c in set(lyr_shacl.objects(None, SH["class"])) if str(c).startswith(BASE_URI) and not cls(c)]
    bad_p = [local(p) for p in set(lyr_shacl.objects(None, SH.path))
             if isinstance(p, rdflib.URIRef) and str(p).startswith(BASE_URI) and not prop(p)]
    assert not (bad_t or bad_c or bad_p), {"targetClass": bad_t[:10], "class": bad_c[:10], "path": bad_p[:10]}


def test_shacl_sparql_parses_and_loads(lyr_shacl):
    for _, q in lyr_shacl.subject_objects(SH.select):
        prepareQuery(str(q).replace("$this", "?this"))
    from pyshacl import validate
    validate(rdflib.Graph(), shacl_graph=load_shapes_for_pyshacl(lyr_shacl), inference="none")


@pytest.fixture(scope="module")
def lyr_abox_store(layer):
    from pyoxigraph import RdfFormat, Store
    store = Store()
    store.load(path=str(layer[2]), format=RdfFormat.TURTLE)
    for f in DATA_FILES:
        store.load(path=str(REPO / "data-sets" / f), format=RdfFormat.TURTLE)
    return store


def test_abox_must_when_hold(lyr_shacl, lyr_abox_store):
    constraints = must_when_constraints(lyr_shacl)
    assert constraints
    bad = {}
    for _, e, _, cls, q in constraints:
        hits = [r[0].value for r in lyr_abox_store.query(as_focus_query(q, cls))]
        if hits:
            bad[e[:80]] = hits[:3]
    assert not bad, bad


def test_abox_list_keys_unique(lyr_shacl, lyr_abox_store):
    bad = {}
    for c, m in lyr_shacl.subject_objects(SH.message):
        if str(m).startswith("Duplicate key"):
            hits = [r[0].value for r in lyr_abox_store.query(str(lyr_shacl.value(c, SH.select)).replace("$this", "?this"))]
            if hits:
                bad[str(m)] = hits[:3]
    assert not bad, bad


def test_layer2_data_conforms(lyr_tbox, lyr_shacl):
    data = rdflib.Graph().parse(REPO / "data-sets" / "layer2_network_service.ttls")
    results = run_pyshacl(data, load_shapes_for_pyshacl(lyr_shacl), lyr_tbox)
    assert not results, results[:10]


def test_top_layer_reproduces_combined(generated, tmp_path):
    """--layer <top> converts the same modules as --layer all, so it gives the same TBox and SHACL."""
    ttl, shacl, _ = run_converter(["--layer", str(LAYERS[-1])], tmp_path, "top")
    for mine, combined in ((ttl, generated["combined"][0]), (shacl, generated["combined"][1])):
        _, only_mine, only_combined = graph_diff(to_isomorphic(rdflib.Graph().parse(mine)),
                                                 to_isomorphic(rdflib.Graph().parse(combined)))
        assert not (len(only_mine) or len(only_combined)), (mine.name, sorted(only_mine)[:5], sorted(only_combined)[:5])
