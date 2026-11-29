"""RFC 7950 statements the ontology's models barely use, on the synthetic misc-test.yang (+ submodule misc-sub):
default, ordered-by, anydata/anyxml, module-level leaf-list/anyxml/uses/choice, action and nested notification,
submodules, extensions, module metadata, bit positions, error-message / error-app-tag."""
import pytest
import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from conftest import run_converter
from helpers import BASE_URI, EX, SH, run_pyshacl

M = "misc-test"
C = EX[f"{M}/c"]
JSON = URIRef(str(RDF) + "JSON")


@pytest.fixture(scope="module")
def misc(fixture_root, tmp_path_factory):
    ttl, shacl, log = run_converter(["--only", f"{M}.yang"], tmp_path_factory.mktemp("misc"), M, yang_root=fixture_root)
    return rdflib.Graph().parse(ttl), rdflib.Graph().parse(shacl), log


def shape(name):
    return EX[f"{M}/c/shape.{name}"]


def test_clean_log(misc):
    assert " - WARNING - " not in misc[2] and "kept as annotations: 0" in misc[2]


@pytest.mark.parametrize("leaf,value", [
    ("p", Literal("8080", datatype=XSD.unsignedShort)),           # inherited from the typedef (7.6.1)
    ("p2", Literal("9090", datatype=XSD.unsignedShort)),          # the leaf's own default wins
    ("en", EX[f"types/{M}/en/y"]),                                # enum individual
    ("id", EX[f"identity/{M}/tcp"]),                              # identity
    ("on", Literal(True)),
])
def test_leaf_defaults(misc, leaf, value):
    assert (shape(leaf), SH.defaultValue, value) in misc[1]


def test_leaf_list_defaults_and_ordered_by(misc):
    tbox, shacl, _ = misc
    assert set(shacl.objects(shape("ll"), EX.yangDefault)) == {Literal("a", datatype=XSD.string), Literal("b", datatype=XSD.string)}
    assert (shape("ll"), EX.orderedBy, Literal("user")) in shacl
    assert (EX[f"{M}/c/entries"], EX.orderedBy, Literal("user")) in tbox


def test_choice_default_case(misc):
    node_shape = next(misc[1].subjects(SH.targetClass, C))
    assert (node_shape, EX.defaultCase, Literal("ch: two")) in misc[1]


def test_bit_positions(misc):
    got = {str(o) for o in misc[1].objects(shape("fl"), EX.bitPosition)}
    assert got == {"a 3", "b 4", "c 1"}                         # 9.7.4.2: b follows the highest so far


def test_error_message_and_app_tag(misc):
    _, shacl, _ = misc
    assert (shape("pat"), EX.errorMessage, Literal("pattern [a-z]+: lowercase only")) in shacl
    assert (shape("pat"), EX.errorAppTag, Literal("pattern [a-z]+: bad-case")) in shacl
    c = next(c for c, e in shacl.subject_objects(EX.yangExpression) if "string-length" in str(e))
    assert (c, SH.message, Literal("too short")) in shacl and (c, EX.errorAppTag, Literal("short")) in shacl


def test_anydata_anyxml(misc):
    tbox, shacl, _ = misc
    assert (EX.blob, RDFS.range, JSON) in tbox and (EX.blob, RDFS.domain, C) in tbox
    assert (EX.doc, RDFS.range, RDF.XMLLiteral) in tbox
    ok = rdflib.Graph(); x = URIRef("urn:test:c")
    ok.add((x, RDF.type, C)); ok.add((x, EX.blob, Literal('{"a": 1}', datatype=JSON)))
    assert not run_pyshacl(ok, shacl, tbox)
    missing = rdflib.Graph(); missing.add((x, RDF.type, C))
    assert any(p == "blob" for _, p, _ in run_pyshacl(missing, shacl, tbox))   # mandatory anydata


@pytest.mark.parametrize("prop", ["top-leaf", "top-list", "top-xml", "g1", "gdata", "tc1", "tc2"])
def test_module_level_nodes(misc, prop):
    """Module-level leaf-list / anyxml / uses / choice (7.1) are converted like a top-level leaf."""
    assert (EX[prop], RDFS.label, Literal(prop)) in misc[0]


def test_action_and_nested_notification(misc):
    tbox = misc[0]
    for kind, name, payload in (("action", "reset", {"delay", "ok"}), ("notification", "changed", {"what"})):
        u = EX[f"{kind}/{M}/c/{name}"]
        assert (u, RDF.type, OWL.Class) in tbox and (u, EX.operationOf, C) in tbox
        assert {str(o) for o in tbox.objects(u, EX.yangPayload)} == payload


def test_submodule_belongs_to_module(misc):
    tbox, shacl, _ = misc
    assert not [u for t in tbox for u in t if isinstance(u, URIRef) and "misc-sub" in str(u).split("/")]
    assert (EX[f"{M}/subc"], RDF.type, OWL.Class) in tbox
    assert (EX[f"typedef/{M}/subtype"], RDF.type, SH.NodeShape) in shacl
    assert (EX[f"{M}/c/sc/shape.s"], SH.maxLength, Literal(4)) in shacl      # typedef via the belongs-to prefix
    assert (EX[f"module/{M}"], EX.includesSubmodule, Literal("misc-sub")) in tbox


def test_extension(misc):
    tbox = misc[0]
    e = EX[f"extension/{M}/note"]
    assert (e, RDF.type, OWL.NamedIndividual) in tbox and (e, EX.extensionArgument, Literal("text")) in tbox
    assert (C, EX.yangExtension, Literal(f"{M}:note container note")) in tbox


def test_module_metadata(misc):
    tbox = misc[0]
    m = EX[f"module/{M}"]
    assert (m, EX.yangVersion, Literal("1.1")) in tbox
    assert (m, OWL.versionInfo, Literal("2026-01-02")) in tbox                  # latest revision
    assert (m, EX.yangNamespace, Literal("urn:test:misc")) in tbox and (m, EX.yangPrefix, Literal("mt")) in tbox
    assert (m, EX.importsModule, EX["module/ietf-yang-types"]) in tbox
    assert str(m).startswith(BASE_URI)


def test_import_revision_mismatch_reported(fixture_root, tmp_path):
    _, _, log = run_converter(["--only", "rev-mismatch.yang"], tmp_path, "rev", yang_root=fixture_root)
    assert "imports ietf-inet-types revision 2010-09-24, but revision 2013-07-15 is loaded" in log
