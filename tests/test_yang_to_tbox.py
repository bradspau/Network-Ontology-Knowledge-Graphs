"""The combined TBox represents every converted YANG construct correctly (checked against pyang's model).

Leaves and containers are matched through prov:wasDerivedFrom (last segment '<prefix>:<name>?<keyword>'),
so properties split into <name>-ref / <name>-value are still found.
"""
import re
from collections import defaultdict

import pytest
from rdflib.namespace import OWL, RDF, RDFS, XSD

from helpers import EX, PROV, pyang_walk

XSD_OF = {"binary": XSD.base64Binary, "boolean": XSD.boolean, "decimal64": XSD.decimal, "empty": XSD.boolean,
          "int8": XSD.byte, "int16": XSD.short, "int32": XSD.int, "int64": XSD.long, "string": XSD.string,
          "uint8": XSD.unsignedByte, "uint16": XSD.unsignedShort, "uint32": XSD.unsignedInt, "uint64": XSD.unsignedLong}
SPECIAL = {"date-and-time": XSD.dateTime, "uri": XSD.anyURI}


@pytest.fixture(scope="module")
def by_segment(tbox):
    """(keyword, name) -> subjects derived from a YANG node of that keyword and name."""
    idx = defaultdict(set)
    for s, o in tbox.subject_objects(PROV.wasDerivedFrom):
        m = re.match(r"(?:[^:/]+:)?([^?/]+)\?([\w-]+)$", str(o).rsplit("/", 1)[-1])
        if m:
            idx[(m.group(2), m.group(1))].add(s)
    return idx


@pytest.fixture(scope="module")
def modules(yang_ctx):
    return [m for m in yang_ctx.modules.values() if m.keyword == "module"]


def base_type(t):
    """Built-in base of a type, following typedefs (pyang i_typedef); special-cased typedefs by name."""
    last = None
    while t is not None and getattr(t, "i_typedef", None) is not None:
        last = t.i_typedef.arg
        if last in SPECIAL:
            return last, last
        t = t.i_typedef.search_one("type")
    return (t.arg if t is not None else None), last


def test_identities_present_and_punned(tbox, modules):
    bad = []
    for m in modules:
        for i in m.search("identity"):
            u = EX[f"identity/{m.arg}/{i.arg}"]
            if not ((u, RDF.type, OWL.Class) in tbox and (u, RDF.type, OWL.NamedIndividual) in tbox):
                bad.append(f"{m.arg}:{i.arg} missing or not punned")
                continue
            for b in i.search("base"):
                bn = b.arg.split(":")[-1]
                if not any(str(o).endswith(f"/{bn}") for o in tbox.objects(u, RDFS.subClassOf)):
                    bad.append(f"{m.arg}:{i.arg} not subClassOf base {bn}")
    assert not bad, bad[:20]


def test_data_nodes_present(tbox, modules, by_segment):
    """Every container/list is a class and every leaf/leaf-list a property; notifications are stub classes."""
    bad = []
    for m in modules:
        for c in pyang_walk(m):
            kw = c.keyword
            if kw in ("choice", "case", "input", "output"):
                continue
            if kw in ("notification", "rpc", "action"):
                if not any((s, RDF.type, OWL.Class) in tbox for s in tbox.subjects(RDFS.label, None) if str(s).endswith(f"/{c.arg}")):
                    bad.append(f"{kw} {c.arg} has no stub class")
                continue
            subs = by_segment.get((kw, c.arg), set())
            if kw in ("container", "list") and not any((s, RDF.type, OWL.Class) in tbox for s in subs):
                bad.append(f"{kw} {m.arg}:{c.arg} not a class")
            if kw in ("leaf", "leaf-list") and not any(
                    (s, RDF.type, OWL.DatatypeProperty) in tbox or (s, RDF.type, OWL.ObjectProperty) in tbox for s in subs):
                bad.append(f"{kw} {m.arg}:{c.arg} not a property")
    assert not bad, bad[:20]


def test_scalar_leaf_ranges_match_yang_types(tbox, modules, by_segment):
    """A leaf's range is its resolved built-in type (catches typedefs falling back to xsd:string)."""
    bad = []
    for m in modules:
        for c in pyang_walk(m):
            if c.keyword not in ("leaf", "leaf-list"):
                continue
            bt, td = base_type(c.search_one("type"))
            want = SPECIAL.get(td) or XSD_OF.get(bt)
            if want is None:
                continue
            props = [s for s in by_segment.get((c.keyword, c.arg), set()) if (s, RDF.type, OWL.DatatypeProperty) in tbox]
            ranges = {r for p in props for r in tbox.objects(p, RDFS.range)}
            if props and want not in ranges and RDFS.Literal not in ranges:
                bad.append(f"{m.arg}:{c.arg} ({td or bt}) expects {tbox.qname(want)}, got {sorted(tbox.qname(r) for r in ranges)}")
    assert not bad, bad[:20]


def test_leafref_ranges_are_target_classes(tbox, modules, by_segment):
    """A leafref property's range is (a superclass of) the class holding the referenced leaf."""
    def target_classes(node):
        par = node.parent
        while par is not None and par.keyword not in ("list", "container"):
            par = par.parent
        return set() if par is None else {s for s in by_segment.get((par.keyword, par.arg), set()) if (s, RDF.type, OWL.Class) in tbox}
    bad = []
    for m in modules:
        for c in pyang_walk(m):
            ptr = getattr(c, "i_leafref_ptr", None)
            if c.keyword not in ("leaf", "leaf-list") or not ptr:
                continue
            want = target_classes(ptr[0])
            props = [s for s in by_segment.get((c.keyword, c.arg), set()) if (s, RDF.type, OWL.ObjectProperty) in tbox]
            rng = {r for p in props for r in tbox.objects(p, RDFS.range)}
            if want and not (want & rng or any((w, RDFS.subClassOf, r) in tbox for w in want for r in rng)):
                bad.append(f"{m.arg}:{c.arg} -> {sorted(tbox.qname(w) for w in want)}, range {sorted(tbox.qname(r) for r in rng)}")
    assert not bad, bad[:20]


def test_state_flags_follow_effective_config(tbox, modules):
    """A leaf property flagged ex:isStateData has no config-true leaf; an all-state leaf name is flagged."""
    cfg = defaultdict(set)
    for m in modules:
        for c in pyang_walk(m):
            if c.keyword in ("leaf", "leaf-list") and getattr(c, "i_config", None) is not None:
                cfg[c.arg].add(bool(c.i_config))
    flagged = {str(s).rsplit("/", 1)[-1] for s in tbox.subjects(EX.isStateData, None) if (s, RDF.type, OWL.Class) not in tbox}
    props = {str(p).rsplit("/", 1)[-1] for p in set(tbox.subjects(RDF.type, OWL.DatatypeProperty)) | set(tbox.subjects(RDF.type, OWL.ObjectProperty))}
    wrongly = sorted(n for n in flagged if True in cfg.get(n, set()))
    missed = sorted(n for n, v in cfg.items() if v == {False} and n not in flagged and n in props)
    assert not wrongly, f"flagged but have config leaves: {wrongly}"
    assert not missed, f"all-state but not flagged: {missed[:20]}"


def test_typedefs_have_shapes(shacl, modules):
    """Every top-level typedef gets a SHACL NodeShape (unions: sh:or, enums: sh:in, identityrefs: sh:class)."""
    from helpers import SH
    missing = [f"{m.arg}:{t.arg}" for m in modules for t in m.search("typedef")
               if (EX[f"typedef/{m.arg}/{t.arg}"], RDF.type, SH.NodeShape) not in shacl]
    assert not missing, missing[:20]
