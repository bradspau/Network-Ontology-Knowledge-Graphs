"""The combined TBox represents every converted YANG construct correctly (checked against pyang's model).

Leaves and containers are matched through prov:wasDerivedFrom (last segment '<prefix>:<name>?<keyword>'),
so properties split into <name>-ref / <name>-value are still found.
"""
import re
from collections import defaultdict

import pytest
from rdflib.namespace import OWL, RDF, RDFS, XSD

from helpers import EX, PROV, REPO, pyang_walk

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


def _leaf_kind(c):
    """'object' for identityref/leafref/instance-identifier/enumeration leaves (through typedefs), else 'datatype'."""
    b, _ = base_type(c.search_one("type"))
    return "object" if b in ("identityref", "leafref", "instance-identifier", "enumeration") else "datatype"


def _property_name(name, kind, kinds):
    """The converter's flat leaf property for a leaf: names with both kinds split into <name>-ref / <name>-value."""
    import sys
    sys.path.insert(0, str(REPO))
    from yang4owl import SHARED_LEAF_PROPERTY_KIND
    if len(kinds) < 2:
        return name
    keep = SHARED_LEAF_PROPERTY_KIND.get(name, "datatype")
    return name if kind == keep else name + ("-ref" if kind == "object" else "-value")


def test_state_flags_follow_effective_config(tbox, modules):
    """A leaf property flagged ex:isStateData has no config-true leaf; an all-state leaf name is flagged."""
    leaves = [c for m in modules for c in pyang_walk(m)
              if c.keyword in ("leaf", "leaf-list") and getattr(c, "i_config", None) is not None]
    kinds = defaultdict(set)
    for c in leaves:
        kinds[c.arg].add(_leaf_kind(c))
    cfg = defaultdict(set)
    for c in leaves:
        cfg[_property_name(c.arg, _leaf_kind(c), kinds[c.arg])].add(bool(c.i_config))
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


def _conditional(c) -> bool:
    """The node exists only while a 'when' holds: its own, or that of the uses/augment it came from (7.21.5)."""
    aug = getattr(c, "i_augment", None)
    return (c.search_one("when") is not None
            or any(u.search_one("when") is not None for u in getattr(c, "i_uses", []) or [])
            or (aug is not None and aug.search_one("when") is not None))


def _mandatory(c) -> bool:
    """RFC 7950 section 3 'mandatory node', counting only nodes required whenever their parent exists."""
    if _conditional(c):
        return False
    if c.keyword in ("leaf", "choice", "anydata", "anyxml"):
        m = c.search_one("mandatory")
        return m is not None and m.arg == "true"
    if c.keyword in ("list", "leaf-list"):
        m = c.search_one("min-elements")
        return m is not None and int(m.arg) > 0
    if c.keyword == "container" and c.search_one("presence") is None:
        return any(_mandatory(x) for x in c.i_children)
    return False


def _walk_data_parents(modules):
    """(class path, pyang child, in-case) for every child of a container/list, choice/case flattened."""
    def walk(node, cpath, in_case):
        for c in getattr(node, "i_children", []) or []:
            if c.keyword in ("choice", "case"):
                yield cpath, c, in_case
                yield from walk(c, cpath, in_case or c.keyword == "case")
            elif c.keyword in ("container", "list"):
                yield cpath, c, in_case
                yield from walk(c, f"{cpath}/{c.arg}", False)
            elif c.keyword in ("leaf", "leaf-list"):
                yield cpath, c, in_case
    for m in modules:
        for top in getattr(m, "i_children", []) or []:
            if top.keyword in ("container", "list"):
                yield from walk(top, f"/{m.arg}/{top.arg}", False)


def _source(which, shacl, modules, archived):
    """(SHACL, pyang modules) of the ontology, or of the archived VPN conversion (only the modules it converted)."""
    if which == "active":
        return shacl, modules
    tbox = archived[0]
    segs = {seg for t in tbox for u in t if str(u).startswith(str(EX)) for seg in str(u)[len(str(EX)):].split("/")}
    return archived[1], [m for m in archived[3] if m.arg in segs]


@pytest.mark.parametrize("which", ["active", "archived"])
def test_mandatory_containers_match_rfc(shacl, modules, archived, which):
    """A non-presence container with a mandatory child is required on its parent (RFC 7950 3, 7.6.5),
    unconditionally when it is not in a case and not under a 'when'; same set as an independent pyang walk.
    Checked on the ontology's models and on the archived VPN models."""
    from helpers import SH
    shacl, modules = _source(which, shacl, modules, archived)
    got = {str(shacl.value(ps, SH.path)) for ps, m in shacl.subject_objects(SH.message) if "holds mandatory nodes" in str(m)}
    want = {str(EX[cpath.lstrip("/") + "/has" + "".join(w.capitalize() for w in c.arg.split("-"))])
            for cpath, c, in_case in _walk_data_parents(modules)
            if c.keyword == "container" and not in_case and _mandatory(c)}
    assert want or which == "active", "no mandatory containers found in the archived models"
    assert got == want, {"missing": sorted(want - got)[:10], "extra": sorted(got - want)[:10]}


@pytest.mark.parametrize("which", ["active", "archived"])
def test_mandatory_choices_match_rfc(shacl, modules, archived, which):
    """Every mandatory choice (7.9.4) not under a 'when' gets a 'no case is present' constraint on its class."""
    from helpers import SH
    shacl, modules = _source(which, shacl, modules, archived)
    got = set()
    for c, m in shacl.subject_objects(SH.message):
        mm = re.match(r"Mandatory choice '([^']+)'", str(m))
        if mm:
            owner = next(shacl.subjects(SH.sparql, c))
            got.add((str(shacl.value(owner, SH.targetClass)), mm.group(1)))
    want = {(str(EX[cpath.lstrip("/")]), c.arg) for cpath, c, _ in _walk_data_parents(modules)
            if c.keyword == "choice" and _mandatory(c)}
    assert want or which == "active", "no mandatory choices found in the archived models"
    assert got == want, {"missing": sorted(want - got), "extra": sorted(got - want)}
