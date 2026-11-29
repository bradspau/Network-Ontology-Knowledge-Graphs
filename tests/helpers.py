"""Helpers shared by the conformance tests."""
import csv
import io
import re
from pathlib import Path

import rdflib
from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

REPO = Path(__file__).resolve().parents[1]
BASE_URI = "http://www.huawei.com/ontology"
EX = rdflib.Namespace(BASE_URI + "/")
SH = rdflib.Namespace("http://www.w3.org/ns/shacl#")
PROV = rdflib.Namespace("http://www.w3.org/ns/prov#")
DATA_FILES = ["ietf-data.ttls", "layer2_network_service.ttls", "chassis-instance-data.ttl",
              "power-energy-data.ttl", "rack-row-data.ttl"]


def load_shapes_for_pyshacl(shacl: rdflib.Graph) -> rdflib.Graph:
    """Copy of a SHACL graph whose patterns Python's re can compile: XSD \\p{N}/\\p{L} -> ASCII classes.
    (Stardog supports the XSD classes; pyshacl does not.)"""
    g = rdflib.Graph()
    for t in shacl:
        g.add(t)
    for s, o in list(g.subject_objects(SH.pattern)):
        n = str(o).replace("\\p{N}", "0-9").replace("\\p{L}", "a-zA-Z")
        if n != str(o):
            g.remove((s, SH.pattern, o))
            g.add((s, SH.pattern, Literal(n)))
    return g


def leaf_properties(g: rdflib.Graph):
    return set(g.subjects(RDF.type, OWL.ObjectProperty)) | set(g.subjects(RDF.type, OWL.DatatypeProperty))


def defined(g: rdflib.Graph, o) -> bool:
    return (o, RDF.type, OWL.Class) in g or (o, RDF.type, OWL.NamedIndividual) in g


def undefined_refs(g: rdflib.Graph, preds=(RDFS.subClassOf, RDFS.range, RDFS.domain)):
    return sorted({o for p in preds for o in g.objects(None, p)
                   if str(o).startswith(BASE_URI) and not defined(g, o)}, key=str)


def must_when_constraints(shacl: rdflib.Graph):
    """[(constraint node, YANG expression, owning NodeShape, target class, SPARQL select)]"""
    out = []
    for c, e in shacl.subject_objects(EX.yangExpression):
        owner = next(shacl.subjects(SH.sparql, c))
        out.append((c, str(e), owner, shacl.value(owner, SH.targetClass), str(shacl.value(c, SH.select))))
    return out


def as_focus_query(select: str, target_class) -> str:
    """A SHACL SPARQL constraint as a standalone query over all instances of the target class."""
    q = select.replace("$this", "?this")
    return q.replace("SELECT ?this WHERE {", f"SELECT ?this WHERE {{\n  ?this a <{target_class}> .", 1)


def readme_sparql_blocks():
    """[(line number, heading, query, expected csv rows or None)] for every ```sparql block in README.md."""
    lines = (REPO / "README.md").read_text().splitlines()
    blocks, heading, i = [], "", 0
    while i < len(lines):
        if lines[i].startswith("#"):
            heading = lines[i].lstrip("# ").strip()
        if lines[i].strip() == "```sparql":
            j = i + 1
            while lines[j].strip() != "```":
                j += 1
            k = j + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            expected = None
            if k < len(lines) and lines[k].strip() == "```csv":
                m = k + 1
                while lines[m].strip() != "```":
                    m += 1
                expected = list(csv.reader(io.StringIO("\n".join(lines[k + 1:m]))))
            blocks.append((i + 1, heading, "\n".join(lines[i + 1:j]), expected))
            i = j
        i += 1
    return blocks


def local(term) -> str:
    return re.sub(r"^.*[/#]", "", str(term))


def pyang_walk(node):
    """Data nodes under a pyang node (notification/rpc/action contents are converted as stubs only)."""
    for c in getattr(node, "i_children", []) or []:
        yield c
        if c.keyword not in ("notification", "rpc", "action"):
            yield from pyang_walk(c)


def anyuri(v: str) -> Literal:
    return Literal(v, datatype=XSD.anyURI)


def run_pyshacl(data: rdflib.Graph, shapes: rdflib.Graph, ont: rdflib.Graph):
    """[(focus node local name, result path local name, message)]"""
    from pyshacl import validate
    _, rep, _ = validate(data, shacl_graph=shapes, ont_graph=ont, inference="none", allow_warnings=True)
    return [(local(rep.value(r, SH.focusNode)), local(rep.value(r, SH.resultPath) or ""), str(rep.value(r, SH.resultMessage)))
            for r in rep.subjects(RDF.type, SH.ValidationResult)]


def single_constraint_shapes(full: rdflib.Graph, constraint, target_class) -> rdflib.Graph:
    """A shapes graph holding only one sh:sparql constraint, on a fresh NodeShape for target_class."""
    sg = rdflib.Graph()
    shp = URIRef("urn:test:shape")
    sg.add((shp, RDF.type, SH.NodeShape))
    sg.add((shp, SH.targetClass, target_class))
    sg.add((shp, SH.sparql, constraint))
    for t in full.triples((constraint, None, None)):
        sg.add(t)
    return sg
