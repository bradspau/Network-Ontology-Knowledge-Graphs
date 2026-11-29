"""RFC 7950 features / if-feature (7.20.1-2) and deviations (7.20.3) on synthetic fixtures
(feature-test.yang; dev-target.yang deviated by dev-dev.yang). The ontology's models use neither."""
import re

import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from conftest import run_converter
from helpers import EX, run_pyshacl

FT = "feature-test"


def convert(fixture_root, out, module, *extra):
    ttl, shacl, log = run_converter(["--only", f"{module}.yang", *extra], out, module, yang_root=fixture_root)
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl), log


def leaves(tbox, cls):
    """Leaf properties of a class (containment links has<Child> left out)."""
    names = {str(p).rsplit("/", 1)[-1] for p in tbox.subjects(RDFS.domain, EX[cls])}
    return {n for n in names if not re.match(r"has[A-Z]", n)}


# (--features arguments, leaves of c, fc present, enum b present, identity fancy present, gx (refine if-feature slow))
# As in pyang, a module listed in --features supports only the features named.
FEATURE_CASES = [
    ([], {"always", "f1", "f3", "mode"}, True, True, True, True),                          # all supported
    (["--features", f"{FT}:fast"], {"always", "f1", "f2", "mode"}, False, False, False, False),
    (["--features", f"{FT}:fast,turbo"], {"always", "f1", "f2", "f3", "mode"}, False, False, True, False),
    (["--features", f"{FT}:turbo"], {"always", "mode"}, False, False, False, False),     # turbo needs fast
    (["--features", f"{FT}:slow"], {"always", "f3", "mode"}, True, True, False, True),
    (["--features", f"{FT}:"], {"always", "mode"}, False, False, False, False),          # none
]


@pytest.mark.parametrize("args,c_leaves,fc,enum_b,fancy,gx", FEATURE_CASES,
                         ids=["all", "fast", "fast+turbo", "turbo-without-fast", "slow", "none"])
def test_if_feature(fixture_root, tmp_path, args, c_leaves, fc, enum_b, fancy, gx):
    tbox, _, log = convert(fixture_root, tmp_path, FT, *args)
    assert leaves(tbox, f"{FT}/c") == c_leaves
    assert ((EX[f"{FT}/c/fc"], RDF.type, OWL.Class) in tbox) is fc
    assert ((EX[f"types/{FT}/mode/b"], RDF.type, OWL.NamedIndividual) in tbox) is enum_b
    assert ((EX[f"identity/{FT}/fancy"], RDF.type, OWL.Class) in tbox) is fancy
    assert ((EX.gx, RDFS.domain, EX[f"{FT}/c/rc"]) in tbox) is gx
    assert " - WARNING - " not in log


def test_features_recorded(fixture_root, tmp_path):
    tbox, shacl, _ = convert(fixture_root, tmp_path, FT, "--features", f"{FT}:fast,turbo")
    sup = {str(s).rsplit("/", 1)[-1]: o.toPython() for s, o in tbox.subject_objects(EX.featureSupported)}
    assert sup == {"fast": True, "slow": False, "turbo": True}
    assert (EX[f"feature/{FT}/fast"], RDFS.comment, Literal("Fast path.")) in tbox
    assert (EX[f"identity/{FT}/fancy"], EX.ifFeature, Literal("turbo")) in tbox
    assert (EX[f"{FT}/c/shape.f2"], EX.ifFeature, Literal("fast and not slow")) in shacl


# ------------------------------------------------------------------ deviations

@pytest.fixture(scope="module")
def deviated(fixture_root, tmp_path_factory):
    return convert(fixture_root, tmp_path_factory.mktemp("dev"), "dev-dev")


TOP = EX["dev-target/top"]


def test_not_supported(deviated):
    tbox, _, log = deviated
    top = leaves(tbox, "dev-target/top")
    assert "gone" not in top and "cb" not in top and "ca" in top            # inline, and inside a case
    assert leaves(tbox, "dev-target/top/gc") == {"gl"}                       # inside a uses
    assert "Deviations applied: 9" in log and " - WARNING - " not in log


def test_replace_type(deviated):
    tbox, _, _ = deviated
    assert (EX.lim, RDFS.range, XSD.unsignedByte) in tbox


def test_delete_units(deviated):
    tbox, shacl, _ = deviated
    assert not list(shacl.objects(EX["dev-target/top/shape.u"], EX.unit))


@pytest.mark.parametrize("label,build,expect", [
    ("conforming", lambda g: None, None),
    ("added mandatory (replaced type)", lambda g: g.remove((TOP_I, EX.lim, None)), "lim"),
    ("added max-elements", lambda g: [g.add((TOP_I, EX.ll, Literal(f"x{i}"))) for i in range(3)], "ll"),
    ("added unique", lambda g: [item(g, n, "same") for n in ("i1", "i2")], "Duplicate unique (v)"),
    ("added mandatory inside a uses", lambda g: g.remove((GC_I, EX.gl, None)), "gl"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_added_constraints(deviated, label, build, expect):
    tbox, shacl, _ = deviated
    g = base()
    build(g)
    results = run_pyshacl(g, shacl, tbox)
    if expect is None:
        assert not results, results
    else:
        assert any(expect in f"{p} {m}" for _, p, m in results), results


TOP_I, GC_I = URIRef("urn:test:top"), URIRef("urn:test:gc")


def base():
    g = rdflib.Graph()
    g.add((TOP_I, RDF.type, TOP))
    g.add((TOP_I, EX.lim, Literal(5, datatype=XSD.unsignedByte)))
    g.add((TOP_I, EX["dev-target/top/hasGc"], GC_I)); g.add((GC_I, RDF.type, EX["dev-target/top/gc"]))
    g.add((GC_I, EX.gl, Literal("x")))
    return g


def item(g, name, v):
    i = URIRef(f"urn:test:{name}")
    g.add((TOP_I, EX["dev-target/top/hasItems"], i)); g.add((i, RDF.type, EX["dev-target/top/items"]))
    g.add((i, EX.id, Literal(name))); g.add((i, EX.v, Literal(v)))


def test_target_alone_is_not_deviated(fixture_root, tmp_path):
    """Deviations come from the deviating module: converting the target alone leaves it intact."""
    tbox, _, _ = convert(fixture_root, tmp_path, "dev-target")
    assert {"gone", "cb"} <= leaves(tbox, "dev-target/top")
    assert (EX.lim, RDFS.range, XSD.unsignedInt) in tbox
