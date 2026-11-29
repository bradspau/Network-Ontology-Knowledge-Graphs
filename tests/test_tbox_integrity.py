"""Whole-graph invariants of the generated TBox (each one guards a bug fixed during the review)."""
import pytest
import rdflib
from rdflib.namespace import OWL, RDF, RDFS, XSD

from conftest import OUTPUTS
from helpers import BASE_URI, EX, defined, leaf_properties, local, undefined_refs


def test_no_undefined_references_in_combined(tbox):
    """Objects of subClassOf/range/domain/type in the ontology namespace are all defined."""
    missing = undefined_refs(tbox, (RDFS.subClassOf, RDFS.range, RDFS.domain, RDF.type))
    assert not missing, [tbox.qname(m) for m in missing[:20]]


@pytest.mark.parametrize("name", [n for n in OUTPUTS if n != "combined"])
def test_partial_tboxes_only_reference_inventory_classes(generated, name):
    """Partial TBoxes may reference only the 3 inventory classes the pragmatics overlay links to."""
    g = rdflib.Graph().parse(generated[name][0])
    allowed = {"passive-device", "component", "network-element"}
    extra = [m for m in undefined_refs(g) if local(m) not in allowed]
    assert not extra, [str(m) for m in extra]


def test_no_property_is_both_object_and_datatype(tbox):
    both = [p for p in leaf_properties(tbox) if (p, RDF.type, OWL.ObjectProperty) in tbox and (p, RDF.type, OWL.DatatypeProperty) in tbox]
    assert not both, [tbox.qname(p) for p in both]


def test_single_domain_and_range(tbox):
    """Several rdfs:domain/range mean their intersection in OWL; shared properties use a generated superclass."""
    multi = [(tbox.qname(p), k) for p in leaf_properties(tbox) for k, pred in (("domain", RDFS.domain), ("range", RDFS.range))
             if len(set(tbox.objects(p, pred))) > 1]
    assert not multi, multi[:20]


def test_generated_superclasses_have_members(tbox):
    for prefix in ("shared-domain/", "shared-range/"):
        for sup in tbox.subjects(RDF.type, OWL.Class):
            if str(sup).startswith(f"{BASE_URI}/{prefix}"):
                assert any(tbox.subjects(RDFS.subClassOf, sup)), f"{tbox.qname(sup)} has no subclasses"


def test_object_properties_have_class_ranges(tbox):
    """An ObjectProperty's range is a class, never a datatype (except instance-identifier leaves)."""
    bad = [(tbox.qname(p), tbox.qname(r)) for p in tbox.subjects(RDF.type, OWL.ObjectProperty)
           for r in tbox.objects(p, RDFS.range)
           if (str(r).startswith(str(XSD)) or r == RDFS.Literal) and (p, EX.isInstanceIdentifier, None) not in tbox]
    assert not bad, bad


def test_at_most_one_unit_per_property(tbox):
    """Units are per path (on SHACL property shapes); the shared property has one only if all leaves agree."""
    multi = [tbox.qname(p) for p in set(tbox.subjects(EX.unit, None)) if len(set(tbox.objects(p, EX.unit))) > 1]
    assert not multi, multi


def test_annotation_terms_declared(tbox):
    """OWL 2 DL needs declarations: metadata terms used on schema terms are owl:AnnotationProperty."""
    for local_name in ("unit", "isStateData", "yangPayload"):
        p = EX[local_name]
        if (None, p, None) in tbox:
            assert (p, RDF.type, OWL.AnnotationProperty) in tbox, f"ex:{local_name} used but not declared"


def test_identities_are_typed_with_their_base(tbox):
    """Identity individuals are rdf:type their base (punning), so SHACL sh:class on identityref values works."""
    bad = []
    for s in tbox.subjects(RDF.type, OWL.NamedIndividual):
        if "/identity/" not in str(s):
            continue
        for base in tbox.objects(s, RDFS.subClassOf):
            if "/identity/" in str(base) and (s, RDF.type, base) not in tbox:
                bad.append((tbox.qname(s), tbox.qname(base)))
    assert not bad, bad[:20]


def test_overlay_cable_roles_declared(tbox):
    """The pragmatic *-cable roles used by the ABox are declared cable-role identities."""
    pid = rdflib.Namespace(f"{BASE_URI}/identity/ietf-nwi-passive-inventory/")
    for role in ("internal-cable", "drop-cable", "access-cable", "branch-cable", "aggregation-cable", "distribution-cable", "trunk-cable"):
        u = pid[role]
        assert (u, RDF.type, OWL.Class) in tbox and (u, RDF.type, OWL.NamedIndividual) in tbox, role
        assert (u, RDFS.subClassOf, pid["cable-role"]) in tbox and (u, RDF.type, pid["cable-role"]) in tbox, role
        assert (u, EX.rolePriority, None) in tbox, role


def test_shared_leaf_properties_not_wrongly_deprecated(tbox):
    """owl:deprecated on a shared leaf property only if every leaf using it is deprecated (ex:name was not)."""
    for n in ("name", "type", "oper-status", "speed", "description"):
        assert (EX[n], OWL.deprecated, None) not in tbox, f"ex:{n} marked deprecated"
    assert (EX["ietf-interfaces/interfaces-state/interface"], OWL.deprecated, None) in tbox


def test_ietf_network_state_tree_is_state_data(tbox):
    """Every class in the config-false ietf-network-state tree is ex:isStateData (config false is inherited)."""
    state = [s for s in tbox.subjects(RDF.type, OWL.Class) if f"{BASE_URI}/ietf-network-state/" in str(s)]
    assert state, "no ietf-network-state classes"
    assert all((s, EX.isStateData, None) in tbox for s in state), \
        [tbox.qname(s) for s in state if (s, EX.isStateData, None) not in tbox]


def test_mixed_config_state_properties_not_flagged(tbox):
    """Leaf names used by both config and state leaves (per pyang) keep their property unflagged."""
    for n in ("description", "name", "node-id", "tp-id", "network-id"):
        assert (EX[n], EX.isStateData, None) not in tbox, f"ex:{n} flagged as state data"


def test_augmented_classes_carry_provenance(tbox):
    """Classes contributed by augments (incl. the -state tree's link/termination-point) have rdfs:isDefinedBy."""
    for s in tbox.subjects(RDF.type, OWL.Class):
        if str(s).endswith(("/networks/network/link", "/networks/network/node/termination-point")):
            assert (s, RDFS.isDefinedBy, None) in tbox, tbox.qname(s)


def test_config_augments_land_on_config_tree(tbox):
    """L2 / inventory-mapping attributes augmenting the config tree are under ietf-network/, not ietf-network-state/."""
    for path in ("ietf-network/networks/network/node/termination-point/l2-termination-point-attributes",
                 "ietf-network/networks/network/link/l2-link-attributes",
                 "ietf-network/networks/network/node/termination-point/inventory-mapping-attributes"):
        assert (EX[path], RDF.type, OWL.Class) in tbox, path


def test_no_owl_haskey_on_nested_lists(tbox):
    """owl:hasKey is global, YANG keys are per parent: keys of nested lists are only checked in SHACL."""
    for cls, lst in tbox.subject_objects(OWL.hasKey):
        for p in rdflib.collection.Collection(tbox, lst):
            assert defined(tbox, cls) and (p, None, None) in tbox, f"hasKey on {cls} uses undeclared {p}"


def test_notifications_are_described(tbox):
    for n in tbox.subjects(RDF.type, OWL.Class):
        if "/notification/" in str(n):
            assert tbox.value(n, RDFS.comment) is not None, tbox.qname(n)
            assert (n, rdflib.URIRef("http://www.w3.org/ns/prov#wasDerivedFrom"), None) in tbox, tbox.qname(n)
