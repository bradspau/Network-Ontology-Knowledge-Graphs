"""RFC 7950 data-node semantics on the synthetic fixture structure-test.yang (most of these constructs are not
used by the ontology's models): each case mutates a conforming instance and checks pyshacl's verdict."""
import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from conftest import convert_fixture
from helpers import EX, run_pyshacl

M = "structure-test"
C = lambda path: EX[f"{M}/{path}"]                      # class
L = lambda path, child: EX[f"{M}/{path}/has{''.join(w.capitalize() for w in child.split('-'))}"]   # containment link
N = lambda name: URIRef(f"urn:test:{name}")


@pytest.fixture(scope="module")
def structure(fixture_root, tmp_path_factory):
    return convert_fixture(fixture_root, tmp_path_factory.mktemp("structure"), f"{M}.yang")


def base():
    """A conforming instance: one item, case tcp, settings, ep with refined-mandatory id and opts/a."""
    g = rdflib.Graph()
    t = N("top")
    g.add((t, RDF.type, C("top")))
    item(g, "i1", "10.0.0.1", 1, "s1")
    g.add((t, EX["tcp-port"], Literal(80, datatype=XSD.unsignedShort)))
    g.add((t, L("top", "settings"), N("settings"))); g.add((N("settings"), RDF.type, C("top/settings")))
    g.add((N("settings"), EX.level, Literal(1, datatype=XSD.unsignedByte)))
    g.add((t, L("top", "ep"), N("ep"))); g.add((N("ep"), RDF.type, C("top/ep")))
    g.add((N("ep"), EX.id, Literal("e1")))
    g.add((N("ep"), L("top/ep", "opts"), N("opts"))); g.add((N("opts"), RDF.type, C("top/ep/opts")))
    g.add((N("opts"), EX.a, Literal("a")))
    g.add((t, EX["strict-ref"], N("i1")))
    return g


def item(g, name, addr, port, site):
    i = N(name)
    g.add((N("top"), L("top", "item"), i)); g.add((i, RDF.type, C("top/item")))
    g.add((i, EX.name, Literal(name))); g.add((i, EX.addr, Literal(addr)))
    g.add((i, EX.port, Literal(port, datatype=XSD.unsignedShort)))
    g.add((i, L("top/item", "loc"), N(name + "-loc"))); g.add((N(name + "-loc"), RDF.type, C("top/item/loc")))
    g.add((N(name + "-loc"), EX.site, Literal(site)))


def drop(g, s, p):
    for o in list(g.objects(s, p)):
        g.remove((s, p, o))


def raw_case(g):
    drop(g, N("top"), EX["tcp-port"]); g.add((N("top"), EX.raw, Literal(True)))


# (label, mutation, expected message fragment or None for "conforms")
CASES = [
    ("baseline", lambda g: None, None),
    # unique (7.8.3), per parent entry; only entries that have all the leaves count
    ("unique addr+port clash", lambda g: item(g, "i2", "10.0.0.1", 1, "s2"), "Duplicate unique (addr port)"),
    ("unique descendant loc/site clash", lambda g: item(g, "i2", "10.0.0.2", 2, "s1"), "Duplicate unique (loc/site)"),
    ("unique distinct", lambda g: item(g, "i2", "10.0.0.2", 2, "s2"), None),
    # list min/max-elements (7.7.5-6)
    ("no list entries", lambda g: [g.remove(t) for t in list(g.triples((N("top"), L("top", "item"), None)))], "entries"),
    ("too many list entries", lambda g: [item(g, f"i{k}", f"10.0.1.{k}", k, f"x{k}") for k in (2, 3, 4)], "entries"),
    # choice (7.9): mandatory, one case only, shorthand and augment-added cases
    ("no case", lambda g: drop(g, N("top"), EX["tcp-port"]), "Mandatory choice 'transport'"),
    ("two cases", lambda g: g.add((N("top"), EX["udp-port"], Literal(53, datatype=XSD.unsignedShort))), "more than one case"),
    ("other case", lambda g: (drop(g, N("top"), EX["tcp-port"]), g.add((N("top"), EX["udp-port"], Literal(53, datatype=XSD.unsignedShort)))), None),
    ("shorthand case", raw_case, None),
    ("augmented case", lambda g: (drop(g, N("top"), EX["tcp-port"]), g.add((N("top"), EX["sctp-port"], Literal(9, datatype=XSD.unsignedShort)))), None),
    ("augmented case + other", lambda g: g.add((N("top"), EX["sctp-port"], Literal(9, datatype=XSD.unsignedShort))), "more than one case"),
    # mandatory leaf in a case: required only while that case is present (7.6.5)
    ("case present, mandatory leaf missing", lambda g: (drop(g, N("top"), EX["tcp-port"]), g.add((N("top"), EX["tcp-opt"], Literal("x")))), "'tcp-port' is required"),
    # non-presence container with a mandatory child is mandatory; presence container is not (3, 7.6.5)
    ("mandatory container missing", lambda g: drop(g, N("top"), L("top", "settings")), "Container settings"),
    ("presence container absent", lambda g: None, None),
    ("presence container without its mandatory leaf",
     lambda g: (g.add((N("top"), L("top", "extra"), N("extra"))), g.add((N("extra"), RDF.type, C("top/extra")))), "must-have"),
    # refine (7.13.2): mandatory on a grouping leaf and on a descendant path, which also makes ep/opts mandatory
    ("refined mandatory leaf missing", lambda g: drop(g, N("ep"), EX.id), "id"),
    ("refined descendant leaf missing", lambda g: drop(g, N("opts"), EX.a), "a"),
    ("container made mandatory by refine missing", lambda g: drop(g, N("ep"), L("top/ep", "opts")), "Container opts"),
    ("ancestor container made mandatory by refine missing", lambda g: drop(g, N("top"), L("top", "ep")), "Container ep"),
    # 'when' makes nodes conditional (7.21.5): not required unconditionally, and absent unless it holds
    ("when container absent", lambda g: None, None),
    ("uses with when: refined-mandatory leaf not required", lambda g: (
        raw_case(g), g.add((N("top"), L("top", "cond-ep"), N("cep"))), g.add((N("cep"), RDF.type, C("top/cond-ep"))),
        g.add((N("cep"), EX.id, Literal("c")))), None),
    ("uses with when false: its nodes must not exist", lambda g: (
        g.add((N("top"), L("top", "cond-ep"), N("cep"))), g.add((N("cep"), RDF.type, C("top/cond-ep"))),
        g.add((N("cep"), EX.id, Literal("c")))), "when on uses"),
    # leafref require-instance (9.9.3)
    ("require-instance false: dangling reference", lambda g: g.add((N("top"), EX.ref, N("nowhere"))), None),
    ("require-instance true: dangling reference", lambda g: (drop(g, N("top"), EX["strict-ref"]), g.add((N("top"), EX["strict-ref"], N("nowhere")))), "must target"),
    ("mandatory leafref missing", lambda g: drop(g, N("top"), EX["strict-ref"]), "strict-ref"),
]


@pytest.mark.parametrize("label,mutate,expect", CASES, ids=[c[0] for c in CASES])
def test_structure(structure, label, mutate, expect):
    tbox, shacl = structure
    g = base()
    mutate(g)
    results = run_pyshacl(g, shacl, tbox)
    if expect is None:
        assert not results, results
    else:
        assert any(expect in f"{path} {msg}" for _, path, msg in results), results


def test_augments_add_nodes(structure):
    """augment inside uses adds 'c' to ep/opts; a top-level augment adds the leaf-list 'tags' (7.17)."""
    tbox, _ = structure
    assert (EX.c, RDFS.domain, C("top/ep/opts")) in tbox
    assert (EX.tags, RDFS.domain, C("top")) in tbox
