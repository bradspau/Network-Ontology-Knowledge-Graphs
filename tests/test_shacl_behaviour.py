"""SHACL behaviour: pyshacl on small instance graphs built against the generated shapes."""
import re

import pytest
import rdflib
from rdflib import BNode, Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from helpers import EX, SH, anyuri, load_shapes_for_pyshacl, must_when_constraints, run_pyshacl, single_constraint_shapes

I = lambda p: URIRef(f"{EX}identity/{p}")
X = URIRef("urn:test:x")


# ---------------------------------------------------------------- typedef shapes (unions, enums, anchoring)

def _typedef_valid(shapes, ont, mod, name, value):
    """Validate one value against a typedef NodeShape through a wrapper property shape."""
    sg = rdflib.Graph()
    for t in shapes:
        sg.add(t)
    wrapper, prop = URIRef("urn:test:wrapper"), BNode()
    sg.add((wrapper, RDF.type, SH.NodeShape)); sg.add((wrapper, SH.targetNode, X))
    sg.add((wrapper, SH.property, prop)); sg.add((prop, SH.path, RDF.value))
    sg.add((prop, SH.node, URIRef(f"{EX}typedef/{mod}/{name}")))
    d = rdflib.Graph(); d.add((X, RDF.value, value))
    return not run_pyshacl(d, sg, ont)        # only the wrapper targets anything in this data


INET, RT, YT = "ietf-inet-types", "ietf-routing-types", "ietf-yang-types"
TYPEDEF_CASES = [
    (INET, "ip-address", Literal("192.0.2.1"), True),
    (INET, "ip-address", Literal("2001:db8::1"), True),
    (INET, "ip-address", Literal("not-an-ip"), False),
    (INET, "ip-address", Literal("junk 192.0.2.1 junk"), False),        # anchoring
    (INET, "ipv4-address", Literal("192.0.2.1%eth0"), True),
    (INET, "ipv4-address", Literal("999.192.0.2.1"), False),            # anchoring
    (INET, "ipv6-address", Literal("x2001:db8::1"), False),
    (INET, "ip-prefix", Literal("10.0.0.0/8"), True),
    (INET, "ip-prefix", Literal("10.0.0.0"), False),
    (INET, "host", Literal("router1.example.com"), True),
    (RT, "timer-value-seconds16", Literal(30, datatype=XSD.unsignedShort), True),
    (RT, "timer-value-seconds16", Literal("infinity"), True),
    (RT, "timer-value-seconds16", Literal("forever"), False),
    (RT, "timer-value-seconds16", Literal(0, datatype=XSD.unsignedShort), False),
    (RT, "mpls-label", Literal(100, datatype=XSD.unsignedInt), True),
    (RT, "mpls-label", Literal(5, datatype=XSD.unsignedInt), False),
    (RT, "route-target-type", URIRef(f"{EX}types/{RT}/route-target-type/import"), True),   # enum individual
    (RT, "route-target-type", URIRef(f"{EX}types/{RT}/route-target-type/bogus"), False),
    (YT, "mac-address", Literal("00:1a:2b:3c:4d:5e"), True),
    (YT, "mac-address", Literal("00:1a:2b:3c:4d:5e:ff"), False),
    (YT, "date-and-time", Literal("2026-11-28T14:00:00Z"), True),
    (YT, "date-and-time", Literal("on 2026-11-28T14:00:00Z"), False),
]


@pytest.fixture(scope="module")
def archived_shapes(archived):
    """pyshacl-compatible shapes + TBox of the archived VPN models (ietf-routing-types is archived with them)."""
    return load_shapes_for_pyshacl(archived[1]), archived[0]


@pytest.mark.parametrize("mod,name,value,expect", TYPEDEF_CASES, ids=lambda v: str(v).rsplit("/", 1)[-1][:24])
def test_typedef_shapes(pyshacl_shapes, tbox, archived_shapes, mod, name, value, expect):
    shapes, ont = archived_shapes if mod == RT else (pyshacl_shapes, tbox)
    assert _typedef_valid(shapes, ont, mod, name, value) is expect


# ---------------------------------------------------------------- property shapes on one class

def _prop_valid(shapes, ont, prop_local, value, cls_contains):
    """Validate one value of ex:<prop> on the class whose property shape for it matches cls_contains."""
    cls = next(URIRef(str(s).rsplit("/shape.", 1)[0]) for s in shapes.subjects(SH.path, EX[prop_local])
               if "/shape." in str(s) and cls_contains in str(s))
    d = rdflib.Graph(); d.add((X, RDF.type, cls)); d.add((X, EX[prop_local], value))
    return not [r for r in run_pyshacl(d, shapes, ont) if r[1] == prop_local]


# (property, value, class whose property shape is used, expected)
IDREF_CASES = [
    ("cable-role", I("ietf-nwi-passive-inventory/drop-cable"), "/cable/", True),
    ("cable-role", I("ietf-nwi-passive-inventory/access"), "/cable/", True),
    ("cable-role", I("iana-hardware/chassis"), "/cable/", False),
    ("class", I("iana-hardware/chassis"), "components/component/", True),
    ("class", I("iana-hardware/port"), "components/component/", True),
    ("class", I("ietf-nwi-passive-inventory/drop-cable"), "components/component/", False),
    ("type-ref", I("iana-if-type/ethernetCsmacd"), "ietf-interfaces/interfaces/interface/", True),  # 2 levels below base
    ("type-ref", URIRef("urn:test:not-an-identity"), "ietf-interfaces/interfaces/interface/", False),
]


@pytest.mark.parametrize("prop,value,cls_part,expect", IDREF_CASES, ids=lambda v: str(v).rsplit("/", 1)[-1])
def test_identityref_values(pyshacl_shapes, tbox, prop, value, cls_part, expect):
    assert _prop_valid(pyshacl_shapes, tbox, prop, value, cls_part) is expect


@pytest.mark.parametrize("cls_part,good", [("geo-location", Literal("12.5", datatype=XSD.decimal)),
                                           ("racks/rack", Literal(42, datatype=XSD.unsignedShort))])
def test_shared_name_keeps_per_class_datatype(pyshacl_shapes, tbox, cls_part, good):
    """ex:height is decimal on geo-location and unsignedShort on a rack; 'tall' fails both."""
    assert _prop_valid(pyshacl_shapes, tbox, "height", good, cls_part)
    assert not _prop_valid(pyshacl_shapes, tbox, "height", Literal("tall"), cls_part)


def test_units_are_per_class(shacl):
    units = {str(s).rsplit("/", 2)[-2]: str(u) for s in shacl.subjects(SH.path, EX.height) for u in shacl.objects(s, EX.unit)}
    assert units.get("geo-location") == "meters" and units.get("rack") == "millimeter", units


# ---------------------------------------------------------------- list keys

N = "http://www.huawei.com/ontology/ietf-network/networks/network"


def _topology(nodes):
    """nodes: {node name: [tp-id or None]}; node 'a2' reuses node-id 'a'."""
    d = rdflib.Graph(); net = URIRef("urn:net")
    d.add((net, RDF.type, URIRef(N))); d.add((net, EX["network-id"], anyuri("n")))
    for node, tps in nodes.items():
        nd = URIRef(f"urn:{node}")
        d.add((nd, RDF.type, URIRef(N + "/node"))); d.add((net, URIRef(N + "/hasNode"), nd))
        d.add((nd, EX["node-id"], anyuri(node.rstrip("2"))))
        for i, tid in enumerate(tps):
            tp = URIRef(f"urn:{node}-tp{i}")
            d.add((tp, RDF.type, URIRef(N + "/node/termination-point"))); d.add((nd, URIRef(N + "/node/hasTerminationPoint"), tp))
            if tid is not None:
                d.add((tp, EX["tp-id"], anyuri(tid)))
    return d


@pytest.mark.parametrize("label,nodes,want", [
    ("same tp-id on two nodes", {"a": ["port_1"], "b": ["port_1"]}, None),
    ("duplicate tp-id in one node", {"a": ["port_1", "port_1"]}, "Duplicate key"),
    ("missing tp-id", {"a": [None]}, "List key"),
    ("duplicate node-id in one network", {"a": [], "a2": []}, "Duplicate key"),
    ("distinct ids", {"a": ["p1", "p2"], "b": ["p1"]}, None),
])
def test_list_keys(pyshacl_shapes, tbox, label, nodes, want):
    msgs = [m for _, _, m in run_pyshacl(_topology(nodes), pyshacl_shapes, tbox) if m.startswith(("Duplicate key", "List key"))]
    if want is None:
        assert not msgs, msgs
    else:
        assert any(m.startswith(want) for m in msgs), msgs


# ---------------------------------------------------------------- must / when: targeted cases

def _run_constraint(shacl, tbox, expr_part, build):
    c, e, owner, cls, _ = next(x for x in must_when_constraints(shacl) if expr_part in x[1])
    d = rdflib.Graph(); build(d, cls)
    from pyshacl import validate
    conforms, _, _ = validate(d, shacl_graph=single_constraint_shapes(shacl, c, cls), ont_graph=tbox, inference="none")
    return conforms


def _comp(cls_iri):
    return lambda d, cls: [d.add(t) for t in ((X, RDF.type, cls), (X, EX["is-main"], Literal(True)), (X, EX["class"], cls_iri))]


def _rel_pos(n):
    def b(d, cls):
        d.add((X, RDF.type, cls)); d.add((X, EX["parent-rel-pos"], Literal(1)))
        for i in range(n): d.add((X, EX.parent, URIRef(f"urn:p{i}")))
    return b


def _device(dev):
    return lambda d, cls: [d.add(t) for t in ((X, RDF.type, cls), (X, EX["device-id"], Literal("D1")), (X, EX["device-type"], dev))]


def _cable(ctype):
    def b(d, cls):
        p = URIRef("urn:cable")
        d.add((X, RDF.type, cls)); d.add((p, URIRef(str(cls).rsplit("/", 1)[0] + "/hasOpticalCable"), X)); d.add((p, EX["cable-type"], ctype))
    return b


def _vpn_type(ident):
    return lambda d, cls: [d.add(t) for t in ((X, RDF.type, cls), (X, EX["vpn-type"], ident))]


def _lag(flag):
    def b(d, cls):
        d.add((X, RDF.type, cls)); d.add((X, EX["member-link-tp"], URIRef("urn:tp")))
        if flag is not None: d.add((X, EX.lag, Literal(flag)))
    return b


def _tag1(pop):
    def b(d, cls):
        d.add((X, RDF.type, cls)); d.add((X, EX["tag-1"], Literal(100)))
        if pop: d.add((X, EX.pop, Literal(1)))
    return b


MW_CASES = [
    ("is-main on chassis", "ianahw:chassis", _comp(I("iana-hardware/chassis")), True),
    ("is-main on port", "ianahw:chassis", _comp(I("iana-hardware/port")), False),
    ("parent-rel-pos, 1 parent", "count(../parent)", _rel_pos(1), True),
    ("parent-rel-pos, 2 parents", "count(../parent)", _rel_pos(2), False),
    ("device-id on passive device", "nwi-passive:passive-device", _device(I("ietf-nwi-passive-inventory/passive-device")), True),
    ("device-id on active device", "nwi-passive:passive-device", _device(I("ietf-nwi-passive-inventory/active-device")), False),
    ("optical-cable on optical fibre", "optical-fiber", _cable(I("ietf-nwi-passive-inventory/optical-fiber")), True),
    ("optical-cable on coaxial", "optical-fiber", _cable(I("ietf-nwi-passive-inventory/coaxial-cable")), False),
    ("vpn-type vpws", "l3vpn", _vpn_type(I("ietf-vpn-common/vpws")), True, "archived"),
    ("vpn-type l3vpn", "l3vpn", _vpn_type(I("ietf-vpn-common/l3vpn")), False, "archived"),
    ("member-link-tp with lag true", "../lag", _lag(True), True),
    ("member-link-tp with lag false", "../lag", _lag(False), False),
    ("member-link-tp without lag", "../lag", _lag(None), False),
    ("tag-1 without pop", "not(../pop)", _tag1(False), True, "archived"),
    ("tag-1 with pop", "not(../pop)", _tag1(True), False, "archived"),
]


@pytest.mark.parametrize("case", MW_CASES, ids=[c[0] for c in MW_CASES])
def test_must_when_targeted(shacl, tbox, archived, case):
    """Cases marked 'archived' use constraints of the archived VPN models (RFC 9291 / RFC 9181)."""
    label, expr_part, build, expect, *src = case
    g, ont = (archived[1], archived[0]) if src == ["archived"] else (shacl, tbox)
    assert _run_constraint(g, ont, expr_part, build) is expect


# ---------------------------------------------------------------- must / when: every single-EXISTS constraint

TRIPLE = re.compile(r"(\$this|\?\w+) <([^>]+)> (\$this|\?\w+) \.")
GUARD = re.compile(r"(\$this|\?\w+) <([^>]+)> (\$this|\?\w+)\s*(?:\.|\})")
TYPE = re.compile(r"(\?\w+) a <([^>]+)> \.")
DERIV = re.compile(r"(\?\w+) <" + re.escape(str(RDFS.subClassOf)) + r">[*+] <([^>]+)> \.")


def _single_exists(shacl):
    out = []
    for c, e, owner, cls, q in must_when_constraints(shacl):
        m = re.search(r"FILTER\(!\((.*)\)\)\s*}\s*$", q, re.S)
        em = re.fullmatch(r"EXISTS \{ (.*?) \}", m.group(1).strip() if m else "", re.S)
        if em and "FILTER" not in em.group(1) and "BIND" not in em.group(1):
            out.append((c, e, cls, q, em.group(1)))
    return out


def test_generic_must_when_behaviour(shacl, tbox):
    """For each constraint whose condition is one positive EXISTS: an instance satisfying the whole chain is
    valid, and the same instance minus the chain's last triple violates."""
    from pyshacl import validate
    cases, failures = _single_exists(shacl), []
    assert cases, "no single-EXISTS must/when constraints found"
    for c, e, cls, q, body in cases:
        var = {}
        node = lambda v: URIRef("urn:test:this") if v == "$this" else var.setdefault(v, URIRef(f"urn:test:{v[1:]}"))
        for v, ident in DERIV.findall(body):
            var[v] = URIRef(ident)
        chain = [(node(s), URIRef(p), node(o)) for s, p, o in TRIPLE.findall(body)]
        types = [(node(v), RDF.type, URIRef(k)) for v, k in TYPE.findall(body)]
        guard = q.split("WHERE {", 1)[1].split("FILTER", 1)[0]
        gtrip = [(node(s), URIRef(p), node(o)) for s, p, o in GUARD.findall(guard.split(" UNION ")[0])]
        if not gtrip and "?cur" in guard:
            g = re.search(r"\$this <([^>]+)> \?cur", guard)
            gtrip = [(node("$this"), URIRef(g.group(1)), URIRef("urn:test:cur"))] if g else []
        if not chain:
            continue
        shapes = single_constraint_shapes(shacl, c, cls)
        results = []
        for triples in (chain, chain[:-1]):
            d = rdflib.Graph(); d.add((node("$this"), RDF.type, cls))
            for t in gtrip + types + triples:
                d.add(t)
            results.append(validate(d, shacl_graph=shapes, ont_graph=tbox, inference="none")[0])
        if results != [True, False]:
            failures.append(f"{e[:70]}: complete chain {'valid' if results[0] else 'violation'}, broken {'valid' if results[1] else 'violation'}")
    assert not failures, "\n".join(failures)
