#!/usr/bin/env python3

"""
YANG to OWL Ontology Converter - VERSION 4.7.35 (Prefix Fix & Augment Provenance)

Release Note: Semantic Interoperability via OWL 2 Punning
This update implements OWL 2 Punning to resolve "dead-end" string traversals common in standard YANG-to-OWL conversions.
The Problem: IETF leafrefs are often treated as simple string literals, which isolates data silos and prevents graph engines from following links between entities.
The Solution: Punning allows properties to function as both owl:DatatypeProperty (for legacy string IDs) and owl:ObjectProperty (for direct URI-to-URI links).
Key Entities: This has been applied to critical "horizontal" connectors including ex:ne-ref (Topology to Network Elements), ex:class (Hardware Classification), and ex:device-ref (Cable termination points).
The Result: Your Knowledge Graph now supports end-to-end traversal in Stardog, allowing queries to "jump" from a logical cable end directly into the physical attributes of active NTDs or passive enclosures. However your graph database needs to support punning.
There is also a section for custom TBOX patch to take the standard yang to owl with its limitations and add explicit ObjectProperties rather than leafref dataproperties. This is currently implemented explicitly for cables to devices providing a direct link without needing to use string to traverse.


ALL IMPROVEMENTS IMPLEMENTED:
1. Container Object Properties 
2. Augmentation Complete Hierarchy 
3. GROUPING EXPANSION WITH REFINE 
4. Imported Module Integration 
5. Leafref Cardinality Constraints 
6. RPC/Notification Processing 
7. Comprehensive PROV Metadata 
8. XSD Constraints Extraction 
9. OWL DATATYPE RESTRICTIONS 
10. ENUMERATION TYPES AS OWL INDIVIDUALS 
11. NESTED GROUPING RESOLUTION 
12. REFINE STATEMENT PROCESSING 
13. GROUPING CONTEXT TRACKING 
14. PATH NORMALIZATION 
15. ENHANCED IdentityRef to Objectproperty 
16. ENHANCED Choices and Cases to disjoint classes 
17. Yang Union types implemented by subclasses 
18. Separated SHACL and fixed namespace collison
19. Removing Case as Classes and moved constraints to shacl.
20. Correcting other paths that hard coded the /for a make shift iri
21. Trying to flatten the cable and fibre
22. Still fixing the uri
23. Add auto generate prefixes to the ontology
24. Make prefixes static
25. add more static prefixes
26. Post yang converter to introduce objectproprties for leafrefs for cable to passive device traversal
27. RDF-star upstream connectivity materialisation pass (ABoxConnectivityEnricher)
    - Adds ex:hasUpstreamDevice / ex:hasDownstreamDevice shortcut triples for every cable (Z→A)
    - Annotates each shortcut with <<...>> ex:viaCable and ex:cableRole (Turtle* / RDF-star)
    - Enables SPARQL property path: ?device ex:hasUpstreamDevice+ ?odf
    - Eliminates bounded UNION / multi-hop workarounds for graph traversal
    - Run: python yang4owl.py --abox-enrich <abox.ttl> --abox-out <enriched.ttls>

Author: YANG-to-OWL Converter v4.7.35
Date: 2026-06-14
"""

import sys
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Any, Set, Tuple
from decimal import Decimal
import logging
import re
import shutil
import tempfile

try:
    from pyang import context, repository, statements as pyang_statements
except ImportError:
    print("ERROR: pyang not found. Install with: pip install pyang")
    sys.exit(1)

from rdflib import Graph, Namespace, URIRef, Literal, RDF, RDFS, XSD, BNode
from rdflib.namespace import OWL, PROV

SH = Namespace("http://www.w3.org/ns/shacl#")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
log = logging.getLogger(__name__)

CABLE_RANK_MAP = {
    "internal-cable":     0,   # unclassified drop; never blocks traversal
    "drop-cable":         1,
    "access-cable":       2,
    "branch-cable":       3,
    "aggregation-cable":  4,
    "distribution-cable": 5,
    "trunk-cable":        6,
}

# YANG cable-role identity (ietf-nwi-passive-inventory) that each pragmatic role refines; drop and
# internal have none.
CABLE_ROLE_YANG_IDENTITY = {
    "access-cable":       "access",
    "branch-cable":       "branch",
    "aggregation-cable":  "aggregation",
    "distribution-cable": "distribution",
    "trunk-cable":        "trunk",
}

# Leaf properties are shared by leaf name. When a name is used by both object-valued leaves (leafref,
# identityref, instance-identifier, enumeration) and literal-valued leaves, the shared ex:<name> keeps
# the datatype meaning and object-valued leaves move to ex:<name>-ref; names listed here keep the object
# meaning instead (literal-valued leaves move to ex:<name>-value), because the ABox uses them that way.
SHARED_LEAF_PROPERTY_KIND = {
    # ABox: ex:class ianaHw:port / ianaHw:module. Both current 'class' leaves are object-valued (identityref,
    # union of identityrefs), so no split happens; kept so a future literal 'class' leaf doesn't take the name.
    "class": "object",
}

# submodule name -> the module it belongs to (RFC 7950 7.2): a submodule's definitions are the module's
SUBMODULE_PARENT: Dict[str, str] = {}


def extract_module_name(filename: str) -> str:
    """Safely normalizes a module name from a filename or argument (a submodule maps to its module)."""
    name = filename.replace('.yang', '')
    if '@' in name: name = name.split('@')[0]
    name = re.sub(r'-\d{4}-\d{2}-\d{2}$', '', name)
    return SUBMODULE_PARENT.get(name, name)


class YangFacets:
    """RFC 7950 type restrictions as value sets, independent of rdflib/pyang statement plumbing.

    Ranges (9.2.4) and lengths (9.4.4) are '|'-separated parts, each a single value or 'lo..hi', where
    'min'/'max' stand for the lowest/highest value allowed by the type being restricted. Restrictions on
    derived types narrow their base (7.3.4), so a value must satisfy every level of a typedef chain: the
    effective set is the intersection of every level's intervals."""

    INT_BOUNDS = {
        'int8': (-2**7, 2**7 - 1), 'int16': (-2**15, 2**15 - 1), 'int32': (-2**31, 2**31 - 1),
        'int64': (-2**63, 2**63 - 1), 'uint8': (0, 2**8 - 1), 'uint16': (0, 2**16 - 1),
        'uint32': (0, 2**32 - 1), 'uint64': (0, 2**64 - 1),
    }
    LENGTH_BOUNDS = (0, 2**64 - 1)
    B64 = "[A-Za-z0-9+/]"

    @classmethod
    def value_bounds(cls, builtin: str, fraction_digits: Optional[int] = None):
        """(lo, hi) of a numeric built-in type; decimal64 depends on fraction-digits (9.3.4)."""
        if builtin in cls.INT_BOUNDS:
            return cls.INT_BOUNDS[builtin]
        if builtin == 'decimal64' and fraction_digits:
            return (Decimal(-2**63).scaleb(-fraction_digits), Decimal(2**63 - 1).scaleb(-fraction_digits))
        return None

    @staticmethod
    def parse_intervals(arg: str, bounds, decimal: bool = False) -> List[Tuple[Any, Any]]:
        """'1..4 | 10 | 20..max' -> [(1, 4), (10, 10), (20, hi)]. Raises ValueError on bad syntax."""
        def num(tok: str):
            tok = tok.strip()
            if tok in ('min', 'max'):
                if bounds is None:
                    raise ValueError(f"'{tok}' without known type bounds")
                return bounds[0] if tok == 'min' else bounds[1]
            return Decimal(tok) if decimal else int(tok)
        out = []
        for part in arg.split('|'):
            lo, sep, hi = part.partition('..')
            a = num(lo)
            b = num(hi) if sep else a
            if a > b:
                raise ValueError(f"empty interval '{part.strip()}'")
            out.append((a, b))
        return out

    @staticmethod
    def intersect(a: List[Tuple[Any, Any]], b: List[Tuple[Any, Any]]) -> List[Tuple[Any, Any]]:
        out = [(max(x0, y0), min(x1, y1)) for x0, x1 in a for y0, y1 in b if max(x0, y0) <= min(x1, y1)]
        return sorted(out)

    @staticmethod
    def xsd_escape(name: str) -> str:
        return re.sub(r"([.\-+*?^$\\|()\[\]{}])", r"\\\1", name)

    @classmethod
    def fraction_digits_pattern(cls, n: int) -> str:
        """Lexical decimals with at most n significant fraction digits (trailing zeros allowed: 1.50 == 1.5)."""
        return rf"[+\-]?(?:[0-9]+(?:\.[0-9]{{0,{n}}}0*)?|\.[0-9]{{1,{n}}}0*)"

    @classmethod
    def bits_pattern(cls, names: List[str]) -> str:
        """A bits value: space-separated bit names (9.7.2), possibly empty."""
        alt = "|".join(cls.xsd_escape(n) for n in names)
        return rf"(?:(?:{alt})(?: +(?:{alt}))*)?"

    @staticmethod
    def bits_duplicate_pattern() -> str:
        """Matches a bits value naming the same bit twice (a bits value is a set)."""
        return r"(?:.* )?([^ ]+) (?:.* )?\1(?: .*)?"

    @classmethod
    def binary_length_pattern(cls, intervals: List[Tuple[int, int]]) -> str:
        """base64 (RFC 4648, no whitespace) whose decoded length in octets lies in one of the intervals
        (9.8.1: the length of a binary is its number of octets). n octets = 3 g + r encode as g full
        4-character groups plus a tail: r=1 'xx==', r=2 'xxx='."""
        g4 = f"(?:{cls.B64}{{4}})"
        tails = {0: "", 1: f"{cls.B64}{{2}}==", 2: f"{cls.B64}{{3}}="}
        alts = []
        for lo, hi in intervals:
            for r, tail in tails.items():
                gmin = max(0, -(-(lo - r) // 3))
                if hi >= cls.LENGTH_BOUNDS[1]:
                    q = f"{{{gmin},}}"
                else:
                    gmax = (hi - r) // 3
                    if gmax < gmin or hi < r:
                        continue
                    q = f"{{{gmin},{gmax}}}"
                alts.append(f"{g4}{q}{tail}")
        return "|".join(alts) if alts else "(?!)"


XSD_NS = "http://www.w3.org/2001/XMLSchema#"
RDFS_LABEL = "<http://www.w3.org/2000/01/rdf-schema#label>"
RDFS_SUBCLASS = "<http://www.w3.org/2000/01/rdf-schema#subClassOf>"


class XNode:
    """A node an XPath expression can stand on: `val` is the SPARQL term of the node (the instance IRI of a
    container/list entry, the value of a leaf), `parent` the term of its parent instance when known, `cpath`
    the class (for a leaf: its parent's class) as the environment understands it, `prop` a leaf's property."""
    __slots__ = ("val", "parent", "cpath", "leaf", "prop", "name")

    def __init__(self, val, parent, cpath, leaf=False, prop=None, name=None):
        self.val, self.parent, self.cpath, self.leaf, self.prop, self.name = val, parent, cpath, leaf, prop, name


class XPathEnv:
    """Schema knowledge for XPathToSparql. child -> ('down', link, child cpath) | ('leaf', property, cpath);
    parent -> (link from parent to child, parent cpath); root -> (class IRI, cpath). None: not resolvable."""
    enum_value_prop = None

    def child(self, cpath, name, prefix): return None
    def parent(self, cpath): return None
    def root(self, prefix, name): return None
    def name_of(self, cpath): return None
    def identity(self, name): raise XPathToSparql.Unsupported(f"identity {name}")
    def is_object(self, prop): return False
    def leafref_target(self, prop): return None


class XPathToSparql:
    """Translate a YANG must/when XPath 1.0 expression (RFC 7950 section 10) into a closed SPARQL boolean
    expression over the flattened graph, for a SHACL sh:sparql constraint.

    Node-sets become graph patterns; XPath's existential semantics (a node-set compared with a value is true
    if some node matches) come from evaluating comparisons inside EXISTS over those patterns. Supported:
    the full expression grammar (or/and, = != < <= > >=, + - * div mod, unary minus, |), location paths
    (absolute and relative; child, parent, self, ancestor(-or-self) axes; predicates; current()/..., deref()/...),
    the XPath 1.0 core functions except sum(), last(), position(), id(), lang(), namespace-uri() (they need
    aggregates, document order or namespaces), and the YANG functions current(), re-match(), deref(),
    derived-from(), derived-from-or-self(), enum-value(), bit-is-set(). Anything else raises Unsupported."""

    class Unsupported(Exception):
        pass

    _TOKEN = re.compile(r"""\s*(?:
        (?P<str>"[^"]*"|'[^']*')
      | (?P<num>\d+(?:\.\d*)?|\.\d+)
      | (?P<sym>\.\.|::|//|!=|<=|>=|[./()\[\],|+\-*=<>@])
      | (?P<name>[A-Za-z_][\w.\-]*(?::(?:[A-Za-z_][\w.\-]*|\*))?)
    )""", re.X)
    _NODE_TYPES = ("node", "text", "comment", "processing-instruction")
    _AXES = ("ancestor", "ancestor-or-self", "attribute", "child", "descendant", "descendant-or-self", "following",
             "following-sibling", "namespace", "parent", "preceding", "preceding-sibling", "self")
    MAX_COUNT = 32

    def __init__(self, expr: str, env: "XPathEnv", ctx: "XNode"):
        self.env, self.ctx = env, ctx
        self.toks = self._lex(expr)
        self.i = 0
        self.n = 0

    # ------------------------------------------------------------------ lexer / parser
    def _lex(self, s: str) -> List[Tuple[str, str]]:
        out, pos = [], 0
        while pos < len(s):
            if s[pos:].strip() == "":
                break
            m = self._TOKEN.match(s, pos)
            if not m or m.end() == pos:
                raise self.Unsupported(f"cannot tokenise at '{s[pos:pos + 15]}'")
            kind = m.lastgroup
            val = m.group(kind)
            # XPath 1.0 section 3.7: after a token that can end an operand, '*' multiplies and
            # and/or/div/mod are operators
            if out and out[-1][1] not in ('@', '::', '(', '[', ',') and out[-1][0] != 'op':
                if kind == 'sym' and val == '*':
                    kind = 'op'
                elif kind == 'name' and val in ('and', 'or', 'div', 'mod'):
                    kind = 'op'
            if kind == 'sym' and val in ('/', '//', '|', '+', '-', '=', '!=', '<', '<=', '>', '>='):
                kind = 'op'
            out.append((kind, val))
            pos = m.end()
        return out

    def _peek(self, k: int = 0) -> Tuple[str, str]:
        return self.toks[self.i + k] if self.i + k < len(self.toks) else ("eof", "")

    def _take(self, val: Optional[str] = None) -> Tuple[str, str]:
        t = self._peek()
        if val is not None and t[1] != val:
            raise self.Unsupported(f"expected '{val}', got '{t[1]}'")
        self.i += 1
        return t

    def _binary(self, sub, ops, tag):
        left = sub()
        while self._peek()[0] == 'op' and self._peek()[1] in ops:
            op = self._take()[1]
            left = (tag, op, left, sub())
        return left

    def _parse(self):
        e = self._or()
        if self._peek()[0] != "eof":
            raise self.Unsupported(f"trailing '{self._peek()[1]}'")
        return e

    def _or(self):
        return self._binary(self._and, ('or',), 'bool')

    def _and(self):
        return self._binary(self._eq, ('and',), 'bool')

    def _eq(self):
        return self._binary(self._rel, ('=', '!='), 'cmp')

    def _rel(self):
        return self._binary(self._add, ('<', '<=', '>', '>='), 'cmp')

    def _add(self):
        return self._binary(self._mul, ('+', '-'), 'arith')

    def _mul(self):
        return self._binary(self._unary, ('*', 'div', 'mod'), 'arith')

    def _unary(self):
        if self._peek() == ('op', '-'):
            self._take()
            return ('neg', self._unary())
        return self._union()

    def _union(self):
        left = self._path()
        while self._peek() == ('op', '|'):
            self._take()
            left = ('union', left, self._path())
        return left

    def _starts_location_path(self) -> bool:
        kind, val = self._peek()
        if kind == 'op' and val in ('/', '//'):
            return True
        if kind == 'sym' and val in ('.', '..', '@', '*'):
            return True
        if kind == 'name':
            nxt = self._peek(1)
            if nxt == ('sym', '::'):
                return True
            if nxt == ('sym', '('):
                return val in self._NODE_TYPES
            return True
        return False

    def _path(self):
        if self._starts_location_path():
            if self._peek() == ('op', '/'):
                self._take()
                kind, val = self._peek()
                steps = self._relative() if (kind == 'name' or (kind == 'sym' and val in ('.', '..', '@', '*'))) else []
                return ('path', True, None, steps)
            if self._peek() == ('op', '//'):
                self._take()
                return ('path', True, None, [('descendant-or-self', ('node',), [])] + self._relative())
            return ('path', False, None, self._relative())
        base = self._primary()
        preds = []
        while self._peek() == ('sym', '['):
            preds.append(self._predicate())
        if preds:
            base = ('filter', base, preds)
        if self._peek()[0] == 'op' and self._peek()[1] in ('/', '//'):
            steps = []
            if self._take()[1] == '//':
                steps.append(('descendant-or-self', ('node',), []))
            return ('path', False, base, steps + self._relative())
        return base

    def _relative(self):
        steps = [self._step()]
        while self._peek()[0] == 'op' and self._peek()[1] in ('/', '//'):
            if self._take()[1] == '//':
                steps.append(('descendant-or-self', ('node',), []))
            steps.append(self._step())
        return steps

    def _step(self):
        kind, val = self._peek()
        if (kind, val) == ('sym', '.'):
            self._take(); return ('self', ('node',), [])
        if (kind, val) == ('sym', '..'):
            self._take(); return ('parent', ('node',), [])
        axis = 'child'
        if (kind, val) == ('sym', '@'):
            self._take(); axis = 'attribute'
        elif kind == 'name' and self._peek(1) == ('sym', '::'):
            axis = self._take()[1]; self._take('::')
            if axis not in self._AXES:
                raise self.Unsupported(f"axis {axis}")
        kind, val = self._take()
        if (kind, val) in (('sym', '*'), ('op', '*')):
            test = ('any',)
        elif kind == 'name' and val in self._NODE_TYPES and self._peek() == ('sym', '('):
            self._take('('); self._take(')'); test = (val,)
        elif kind == 'name':
            pfx, _, local = val.rpartition(':')
            test = ('any',) if local == '*' else ('name', pfx or None, local)
        else:
            raise self.Unsupported(f"unexpected '{val}' in a location step")
        preds = []
        while self._peek() == ('sym', '['):
            preds.append(self._predicate())
        return (axis, test, preds)

    def _predicate(self):
        self._take('[')
        e = self._or()
        self._take(']')
        return e

    def _primary(self):
        kind, val = self._peek()
        if (kind, val) == ('sym', '('):
            self._take(); e = self._or(); self._take(')')
            return e
        if kind == 'str':
            self._take(); return ('lit', val[1:-1])
        if kind == 'num':
            self._take(); return ('num', val)
        if kind == 'sym' and val == '$':
            raise self.Unsupported("variables")
        if kind == 'name' and self._peek(1) == ('sym', '('):
            name = self._take()[1]; self._take('(')
            args = []
            if self._peek() != ('sym', ')'):
                args.append(self._or())
                while self._peek() == ('sym', ','):
                    self._take(); args.append(self._or())
            self._take(')')
            return ('call', name.split(':')[-1] if name.startswith('yang:') else name, args)
        raise self.Unsupported(f"unexpected '{val}'")

    # ------------------------------------------------------------------ values
    # ('ns', [patterns], XNode) | (type, [patterns], sparql expression) with type in bool/num/str
    def _var(self) -> str:
        self.n += 1
        return f"?v{self.n}"

    @staticmethod
    def _q(s: str) -> str:
        return '"' + s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n') + '"'

    @staticmethod
    def _close(pats: List[str], expr: str) -> str:
        pats = [p for p in pats if p]
        if not pats:
            return expr
        body = " ".join(pats)
        return f"EXISTS {{ {body} }}" if expr == "true" else f"EXISTS {{ {body} FILTER({expr}) }}"

    def _string_of(self, v):
        """(patterns, SPARQL string expression) of a value; a node's string-value is its value, or the label
        of an enum/identity individual it points to."""
        kind, pats, x = v
        if kind == 'ns':
            node = x
            if node.val is None:
                raise self.Unsupported("value of a dereferenced node")
            if node.prop is not None and self.env.is_object(node.prop):
                lab = self._var()
                return pats + [f"OPTIONAL {{ {node.val} {RDFS_LABEL} {lab} }}"], f"COALESCE(STR({lab}), STR({node.val}))"
            return pats, f"STR({node.val})"
        if kind == 'str':
            return pats, x
        if kind == 'num':
            return pats, f"STR({x})"
        return pats, f'IF({x}, "true", "false")'

    def _number_of(self, v):
        kind, pats, x = v
        if kind == 'ns':
            if x.val is None:
                raise self.Unsupported("value of a dereferenced node")
            return pats, f"<{XSD_NS}double>(STR({x.val}))"
        if kind == 'num':
            return pats, x
        if kind == 'str':
            return pats, f"<{XSD_NS}double>({x})"
        return pats, f"IF({x}, 1, 0)"

    def _bool_of(self, v):
        kind, pats, x = v
        if kind == 'ns':
            return pats, "true"
        if kind == 'num':
            return pats, f"({x} != 0)"
        if kind == 'str':
            return pats, f"(STRLEN({x}) > 0)"
        return pats, x

    def _closed_bool(self, v) -> str:
        return self._close(*self._bool_of(v))

    # ------------------------------------------------------------------ compile
    def translate(self) -> str:
        return self._closed_bool(self._compile(self._parse(), self.ctx))

    def _compile(self, e, ctx):
        tag = e[0]
        if tag == 'bool':
            _, op, a, b = e
            x, y = self._closed_bool(self._compile(a, ctx)), self._closed_bool(self._compile(b, ctx))
            return ('bool', [], f"({x} {'&&' if op == 'and' else '||'} {y})")
        if tag == 'cmp':
            return self._comparison(e[1], e[2], e[3], ctx)
        if tag == 'arith':
            _, op, a, b = e
            pa, x = self._number_of(self._compile(a, ctx))
            pb, y = self._number_of(self._compile(b, ctx))
            if op == 'mod':
                expr = f"({x} - {y} * <{XSD_NS}integer>({x} / {y}))"
            else:
                expr = f"({x} {'/' if op == 'div' else op} {y})"
            return ('num', pa + pb, expr)
        if tag == 'neg':
            p, x = self._number_of(self._compile(e[1], ctx))
            return ('num', p, f"(-{x})")
        if tag == 'lit':
            return ('str', [], self._q(e[1]))
        if tag == 'num':
            return ('num', [], f"{float(e[1])!r}" if '.' in e[1] else e[1])
        if tag == 'union':
            return self._union_nodes(e, ctx)
        if tag == 'path':
            return self._path_nodes(e, ctx)
        if tag == 'filter':
            v = self._compile(e[1], ctx)
            if v[0] != 'ns':
                raise self.Unsupported("predicate on a non-node-set")
            return self._apply_predicates(v[1], v[2], e[2])
        if tag == 'call':
            return self._call(e[1], e[2], ctx)
        raise self.Unsupported(f"expression {tag}")

    # ------------------------------------------------------------------ node-sets
    def _path_nodes(self, e, ctx):
        _, absolute, base, steps = e
        pats: List[str] = []
        if base is not None:
            v = self._compile(base, ctx)
            if v[0] != 'ns':
                raise self.Unsupported("path step after a non-node-set")
            pats, node = list(v[1]), v[2]
        elif absolute:
            if not steps:
                raise self.Unsupported("the root node")
            axis, test, preds = steps[0]
            if axis != 'child' or test[0] != 'name':
                raise self.Unsupported("absolute path must start with a name")
            hit = self.env.root(test[1], test[2])
            if hit is None:
                raise self.Unsupported(f"absolute path /{test[2]} not resolvable")
            cls, cpath = hit
            var = self._var()
            pats, node = [f"{var} a <{cls}> ."], XNode(var, None, cpath, name=test[2])
            pats, node = self._apply_predicates(pats, node, preds)[1:]
            steps = steps[1:]
        else:
            node = ctx
        for axis, test, preds in steps:
            pats, node = self._step_from(pats, node, axis, test)
            pats, node = self._apply_predicates(pats, node, preds)[1:]
        return ('ns', pats, node)

    def _step_from(self, pats, node, axis, test):
        if axis == 'self':
            if test[0] in ('node', 'text') or (test[0] == 'name' and test[2] == node.name):
                return pats, node
            raise self.Unsupported("self:: with a name test")
        if axis == 'parent':
            if test[0] != 'node' and not (test[0] == 'name'):
                raise self.Unsupported("parent:: node test")
            up = self._parent(pats, node)
            if test[0] == 'name' and up[1].name not in (None, test[2]):
                raise self.Unsupported(f"parent is not {test[2]}")
            return up
        if axis in ('ancestor', 'ancestor-or-self'):
            if test[0] != 'name':
                raise self.Unsupported(f"{axis}:: node test")
            cur_pats, cur = pats, node
            if axis == 'ancestor-or-self' and not cur.leaf and cur.name == test[2]:
                return cur_pats, cur
            for _ in range(64):
                cur_pats, cur = self._parent(cur_pats, cur)
                if cur.name == test[2]:
                    return cur_pats, cur
            raise self.Unsupported(f"no ancestor {test[2]}")
        if axis == 'child':
            if test[0] == 'text':
                if not node.leaf:
                    raise self.Unsupported("text() of a non-leaf")
                return pats, node
            if test[0] != 'name':
                raise self.Unsupported(f"child::{test[0]}")
            if node.leaf:
                raise self.Unsupported("a child of a leaf")
            hit = self.env.child(node.cpath, test[2], test[1])
            if hit is None:
                raise self.Unsupported(f"'{test[2]}' not found")
            var = self._var()
            if hit[0] == 'down':
                return pats + [f"{node.val} <{hit[1]}> {var} ."], XNode(var, node.val, hit[2], name=test[2])
            return pats + [f"{node.val} <{hit[1]}> {var} ."], XNode(var, node.val, hit[2], True, hit[1], test[2])
        raise self.Unsupported(f"{axis}:: axis")

    def _parent(self, pats, node):
        if node.leaf:
            return pats, XNode(node.parent, None, node.cpath, name=self.env.name_of(node.cpath))
        if node.parent is not None:
            hit = self.env.parent(node.cpath)
            pc = hit[1] if hit else None
            return pats, XNode(node.parent, None, pc, name=self.env.name_of(pc) if pc is not None else None)
        hit = self.env.parent(node.cpath)
        if hit is None:
            raise self.Unsupported("'..' not resolvable")
        link, pcpath = hit
        var = self._var()
        return pats + [f"{var} <{link}> {node.val} ."], XNode(var, None, pcpath, name=self.env.name_of(pcpath))

    def _apply_predicates(self, pats, node, preds):
        for p in preds:
            v = self._compile(p, node)
            if v[0] == 'num':
                raise self.Unsupported("positional predicate")
            pats = pats + [f"FILTER({self._closed_bool(v)})"]
        return ('ns', pats, node)

    def _union_nodes(self, e, ctx):
        """A union of node-sets: each branch binds the same variable (only its value can be used)."""
        branches = []
        def collect(x):
            if x[0] == 'union':
                collect(x[1]); collect(x[2])
            else:
                branches.append(x)
        collect(e)
        var = self._var()
        parts, leaf, prop = [], True, None
        for b in branches:
            v = self._compile(b, ctx)
            if v[0] != 'ns':
                raise self.Unsupported("union of non-node-sets")
            node = v[2]
            if node.val is None:
                raise self.Unsupported("union of dereferenced nodes")
            parts.append("{ " + " ".join(v[1] + [f"BIND({node.val} AS {var})" if node.val != var else ""]) + " }")
            leaf = leaf and node.leaf
            prop = node.prop if prop is None else prop
        return ('ns', [" UNION ".join(parts)], XNode(var, None, None, leaf, prop if leaf else None))

    # ------------------------------------------------------------------ comparisons
    def _comparison(self, op, a, b, ctx):
        for x, y, flip in ((a, b, False), (b, a, True)):
            if x[0] == 'call' and x[1] == 'count':
                return self._count_cmp(op, x, y, ctx, flip)
        va, vb = self._compile(a, ctx), self._compile(b, ctx)
        if op in ('=', '!='):
            kinds = {va[0], vb[0]}
            if 'bool' in kinds:
                pa, x = self._bool_of(va); pb, y = self._bool_of(vb)
                x, y = self._close(pa, x), self._close(pb, y)
                return ('bool', [], f"({x} {op} {y})")
            if 'num' in kinds:
                pa, x = self._number_of(va); pb, y = self._number_of(vb)
                return ('bool', pa + pb, f"({x} {op} {y})")
            for n, s in ((va, vb), (vb, va)):
                special = self._object_equals(n, s, b if n is va else a)
                if special is not None:
                    pats, expr = special
                    return ('bool', pats, expr if op == '=' else f"!({expr})")
            pa, x = self._string_of(va); pb, y = self._string_of(vb)
            return ('bool', pa + pb, f"({x} {op} {y})")
        pa, x = self._number_of(va); pb, y = self._number_of(vb)
        return ('bool', pa + pb, f"({x} {op} {y})")

    def _object_equals(self, n, s, s_ast):
        """node = 'literal' where the node holds an IRI (enum individual or identity): match the identity the
        literal names, or the individual's label (enum name / identity name)."""
        if n[0] != 'ns' or s_ast[0] != 'lit' or n[2].prop is None or not self.env.is_object(n[2].prop):
            return None
        lit = s_ast[1]
        pats, sv = self._string_of(n)
        alts = [f"{sv} = {self._q(lit)}", f"{sv} = {self._q(lit.split(':')[-1])}"]
        try:
            alts.insert(0, f"{n[2].val} = <{self.env.identity(lit)}>")
        except XPathToSparql.Unsupported:
            pass
        return pats, "(" + " || ".join(alts) + ")"

    def _count_cmp(self, op, count_ast, other_ast, ctx, flip):
        if len(count_ast[2]) != 1:
            raise self.Unsupported("count() takes one node-set")
        if other_ast[0] != 'num':
            raise self.Unsupported("count() compared with a non-constant")
        n = float(other_ast[1])
        if flip:
            op = {'<': '>', '<=': '>=', '>': '<', '>=': '<='}.get(op, op)
        import math
        def ge(k):
            if k <= 0:
                return "true"
            if k > self.MAX_COUNT:
                raise self.Unsupported(f"count() bound {k}")
            pats, vals = [], []
            for _ in range(k):
                v = self._compile(count_ast[2][0], ctx)
                if v[0] != 'ns' or v[2].val is None:
                    raise self.Unsupported("count() of a non-node-set")
                pats += v[1]; vals.append(v[2].val)
            distinct = " && ".join(f"{x} != {y}" for i, x in enumerate(vals) for y in vals[i + 1:])
            return self._close(pats, distinct or "true")
        if op == '>':
            out = ge(math.floor(n) + 1)
        elif op == '>=':
            out = ge(math.ceil(n))
        elif op == '<':
            out = f"!({ge(math.ceil(n))})"
        elif op == '<=':
            out = f"!({ge(math.floor(n) + 1)})"
        else:
            eq = f"({ge(int(n))} && !({ge(int(n) + 1)}))" if n == int(n) else "false"
            out = eq if op == '=' else f"!({eq})"
        return ('bool', [], out)

    # ------------------------------------------------------------------ functions
    def _call(self, name, args, ctx):
        def arity(lo, hi=None):
            if not (lo <= len(args) <= (lo if hi is None else hi)):
                raise self.Unsupported(f"{name}() with {len(args)} arguments")
        def s(i):
            return self._string_of(self._compile(args[i], ctx)) if i < len(args) else self._string_of(('ns', [], ctx))
        def num(i):
            return self._number_of(self._compile(args[i], ctx))
        def nodes(i):
            v = self._compile(args[i], ctx)
            if v[0] != 'ns':
                raise self.Unsupported(f"{name}() needs a node-set")
            return v
        if name == 'current':
            arity(0)
            return ('ns', [], self.ctx)
        if name in ('true', 'false'):
            arity(0)
            return ('bool', [], name)
        if name == 'not':
            arity(1)
            return ('bool', [], f"!({self._closed_bool(self._compile(args[0], ctx))})")
        if name == 'boolean':
            arity(1)
            return ('bool', [], self._closed_bool(self._compile(args[0], ctx)))
        if name == 'string':
            arity(0, 1); p, x = s(0); return ('str', p, x)
        if name == 'number':
            arity(0, 1)
            p, x = num(0) if args else self._number_of(('ns', [], ctx))
            return ('num', p, x)
        if name == 'concat':
            if len(args) < 2:
                raise self.Unsupported("concat() needs two arguments")
            parts = [s(i) for i in range(len(args))]
            return ('str', [p for ps, _ in parts for p in ps], "CONCAT(" + ", ".join(x for _, x in parts) + ")")
        if name in ('starts-with', 'contains', 'substring-before', 'substring-after'):
            arity(2)
            (pa, x), (pb, y) = s(0), s(1)
            fn = {'starts-with': 'STRSTARTS', 'contains': 'CONTAINS', 'substring-before': 'STRBEFORE',
                  'substring-after': 'STRAFTER'}[name]
            return ('bool' if name in ('starts-with', 'contains') else 'str', pa + pb, f"{fn}({x}, {y})")
        if name == 'substring':
            arity(2, 3)
            (pa, x), (pb, st) = s(0), num(1)
            # XPath 1.0 substring: characters at positions p with round(start) <= p < round(start) + round(len)
            start = f"ROUND({st})"
            if len(args) == 3:
                pc, ln = num(2)
                end = f"({start} + ROUND({ln}))"
                lo = f"IF({start} < 1, 1, {start})"
                return ('str', pa + pb + pc, f"IF({end} <= {lo}, \"\", SUBSTR({x}, <{XSD_NS}integer>({lo}), <{XSD_NS}integer>({end} - {lo})))")
            return ('str', pa + pb, f"SUBSTR({x}, <{XSD_NS}integer>(IF({start} < 1, 1, {start})))")
        if name == 'string-length':
            arity(0, 1); p, x = s(0); return ('num', p, f"STRLEN({x})")
        if name == 'normalize-space':
            arity(0, 1); p, x = s(0)
            return ('str', p, f'REPLACE(REPLACE({x}, "^[ \\\\t\\\\n\\\\r]+|[ \\\\t\\\\n\\\\r]+$", ""), "[ \\\\t\\\\n\\\\r]+", " ")')
        if name == 'translate':
            arity(3)
            if args[1][0] != 'lit' or args[2][0] != 'lit':
                raise self.Unsupported("translate() with non-literal character maps")
            p, x = s(0)
            src, dst, seen = args[1][1], args[2][1], []
            for ch in src:
                if ch not in seen:
                    seen.append(ch)
            # simultaneous mapping: first to private-use placeholders, then to the targets
            for k, ch in enumerate(seen):
                x = f"REPLACE({x}, {self._q(re.escape(ch))}, {self._q(chr(0xE000 + k))})"
            for k, ch in enumerate(seen):
                to = dst[src.index(ch)] if src.index(ch) < len(dst) else ""
                x = f"REPLACE({x}, {self._q(chr(0xE000 + k))}, {self._q(to.replace('$', '$$'))})"
            return ('str', p, x)
        if name in ('floor', 'ceiling', 'round'):
            arity(1); p, x = num(0)
            return ('num', p, f"{ {'floor': 'FLOOR', 'ceiling': 'CEIL', 'round': 'ROUND'}[name] }({x})")
        if name in ('local-name', 'name'):
            arity(0, 1)
            v = nodes(0) if args else ('ns', [], ctx)
            if v[2].name is None:
                raise self.Unsupported(f"{name}() of an unnamed node")
            return ('str', v[1], self._q(v[2].name))
        if name == 're-match':
            arity(2)
            if args[1][0] != 'lit':
                raise self.Unsupported("re-match() with a non-literal pattern")
            p, x = s(0)
            return ('bool', p, f"REGEX({x}, {self._q('^(?:' + args[1][1] + ')$')})")
        if name in ('derived-from', 'derived-from-or-self'):
            arity(2)
            if args[1][0] != 'lit':
                raise self.Unsupported(f"{name}() with a non-literal identity")
            v = nodes(0)
            if v[2].val is None:
                raise self.Unsupported(f"{name}() of a dereferenced node")
            path = "*" if name.endswith("or-self") else "+"
            return ('bool', v[1] + [f"{v[2].val} {RDFS_SUBCLASS}{path} <{self.env.identity(args[1][1])}> ."], "true")
        if name == 'enum-value':
            arity(1)
            v = nodes(0)
            if self.env.enum_value_prop is None or v[2].val is None:
                raise self.Unsupported("enum-value() without enum values")
            n = self._var()
            return ('num', v[1] + [f"{v[2].val} <{self.env.enum_value_prop}> {n} ."], n)
        if name == 'bit-is-set':
            arity(2)
            v = nodes(0)
            (pb, bit) = s(1)
            p, x = self._string_of(v)
            return ('bool', p + pb, f'REGEX({x}, CONCAT("(^| )", {bit}, "( |$)"))')
        if name == 'deref':
            arity(1)
            v = nodes(0)
            node = v[2]
            target = self.env.leafref_target(node.prop) if node.prop is not None else None
            if target is None:
                raise self.Unsupported("deref() of a non-leafref")
            # a leafref value is the referenced entry; the referenced leaf is one of its children
            return ('ns', v[1], XNode(None, node.val, target, True, None, None))
        if name == 'count':
            raise self.Unsupported("count() outside a comparison with a constant")
        raise self.Unsupported(f"function {name}()")


class ClassTreeXPathEnv(XPathEnv):
    """XPath names resolved over the converter's class tree (class paths, Step 8 containment links, leaf
    properties by rdfs:domain); unprefixed names belong to the module that defines the expression."""

    def __init__(self, conv: Any, stmt: Any):
        self.conv, self.stmt = conv, stmt
        self.enum_value_prop = conv.ex.enumValue

    def _declared(self, link: URIRef) -> bool:
        return (link, RDF.type, OWL.ObjectProperty) in self.conv.graph

    def child(self, cpath, name, prefix):
        c = self.conv
        if not isinstance(cpath, str):
            return None
        child_path = f"{cpath}/{name}"
        if child_path in c.class_paths:
            link = c._child_link(cpath, child_path)
            return ('down', link, child_path) if self._declared(link) else None
        cls = c.class_paths.get(cpath)
        hits = [c.ex[n] for n in (name, f"{name}-ref", f"{name}-value")
                if cls is not None and (c.ex[n], RDFS.domain, cls) in c.graph]
        return ('leaf', hits[0], cpath) if len(hits) == 1 else None

    def parent(self, cpath):
        c = self.conv
        if not isinstance(cpath, str) or cpath.count('/') < 2:
            return None
        parent = cpath.rsplit('/', 1)[0]
        link = c._child_link(parent, cpath)
        return (link, parent) if parent in c.class_paths and self._declared(link) else None

    def root(self, prefix, name):
        c = self.conv
        mod = c._get_target_module_from_prefix(self.stmt, prefix) if prefix else c._get_typedef_module(self.stmt)
        path = f"/{mod}/{name}"
        return (c.class_paths[path], path) if path in c.class_paths else None

    def name_of(self, cpath):
        return cpath.rsplit('/', 1)[-1] if isinstance(cpath, str) else None

    def identity(self, name):
        return self.conv._xpath_identity(self.stmt, name)

    def is_object(self, prop):
        return (prop, RDF.type, OWL.ObjectProperty) in self.conv.graph

    def leafref_target(self, prop):
        for rng in self.conv.graph.objects(prop, RDFS.range):
            path = self.conv._class_path_of(rng)
            if path is not None:
                return path
        return None


class SiblingXPathEnv(ClassTreeXPathEnv):
    """Before the class tree is complete (and for grouping classes, which have no class path): only the
    constrained node's siblings are known. cpath 'CTX' is a container/list context, 'PARENT' its parent."""

    def __init__(self, conv: Any, node_stmt: Any, must_stmt: Any):
        super().__init__(conv, must_stmt)
        self.node_stmt = node_stmt

    def child(self, cpath, name, prefix):
        if cpath != 'PARENT':
            return None
        prop = self.conv._sibling_property(self.node_stmt, name)
        return ('leaf', prop, 'PARENT') if prop is not None else None

    def parent(self, cpath):
        return (None, 'PARENT') if cpath == 'CTX' else None

    def root(self, prefix, name):
        return None

    def name_of(self, cpath):
        return None

    def leafref_target(self, prop):
        return None


class YANGTypeResolver:
    BUILTIN_TYPES = {
        'binary': XSD.base64Binary, 'bits': RDFS.Literal, 'boolean': XSD.boolean,
        'decimal64': XSD.decimal, 'empty': XSD.boolean, 'enumeration': RDFS.Literal,
        'int8': XSD.byte, 'int16': XSD.short, 'int32': XSD.int, 'int64': XSD.long,
        'string': XSD.string, 'uint8': XSD.unsignedByte, 'uint16': XSD.unsignedShort,
        'uint32': XSD.unsignedInt, 'uint64': XSD.unsignedLong,
        'inet:ip-address': XSD.string, 'yang:date-and-time': XSD.dateTime,
        'yang:counter32': XSD.unsignedInt, 'yang:counter64': XSD.unsignedLong,
        'inet:uri': XSD.anyURI,
    }

    def __init__(self):
        self.typedefs: Dict[str, Any] = {}

    def register_typedef(self, module_name: str, name: str, typedef: Any) -> None:
        self.typedefs[f"{module_name}:{name}"] = typedef

    def resolve_type(self, type_stmt: Any, current_module: str, prefix_resolver) -> URIRef:
        type_name = getattr(type_stmt, 'arg', None)
        if not type_name: return XSD.string
        
        if type_name in self.BUILTIN_TYPES: return self.BUILTIN_TYPES[type_name]
        
        clean_name = type_name.split(':')[-1]
        if clean_name in self.BUILTIN_TYPES: return self.BUILTIN_TYPES[clean_name]
        
        target_mod = current_module
        if ':' in type_name:
            prefix = type_name.split(':')[0]
            target_mod = prefix_resolver(type_stmt, prefix)
            
        typedef_key = f"{target_mod}:{clean_name}"
        if typedef_key in self.typedefs:
            typedef_stmt = self.typedefs[typedef_key]
            if hasattr(typedef_stmt, 'substmts'):
                for sub in typedef_stmt.substmts:
                    if sub.keyword == 'type':
                        return self.resolve_type(sub, target_mod, prefix_resolver)
        return XSD.string

class YANGDependencyResolver:
    def __init__(self, yang_dir: Path):
        self.yang_dir = Path(yang_dir)
        self.repo = repository.FileRepository(str(self.yang_dir))
        self.ctx = context.Context(self.repo)
        self.modules: Dict[str, Any] = {}

    def load_all_modules(self, yang_files: List[str]) -> None:
        for yang_file in yang_files:
            self.load_module(yang_file)
        for yang_file in sorted(self.yang_dir.glob("*.yang")):
            if yang_file.name not in self.modules:
                self.load_module(yang_file.name)

    def load_module(self, filename: str) -> Optional[Any]:
        if filename in self.modules: return self.modules[filename]
        filepath = self.yang_dir / filename
        if not filepath.exists(): return None
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
            module = self.ctx.add_module(filename, text)
            if not module:
                log.error(f"Failed to parse: {filename}")
                return None
            self.modules[filename] = module
            log.info(f"✓ Loaded {filename}")
            return module
        except Exception as e:
            log.error(f"Error loading {filename}: {e}")
            return None

class IdentityResolver:
    def __init__(self, modules: Dict[str, Any]):
        self.modules = modules
        self.identity_map: Dict[str, Any] = {}
        self.identity_bases: Dict[str, List[str]] = {}
        self._collect_all_identities()

    def _collect_all_identities(self) -> None:
        for module_name, module in self.modules.items():
            mod_clean = extract_module_name(module_name)
            if not hasattr(module, 'substmts'): continue
            for stmt in module.substmts:
                if hasattr(stmt, 'keyword') and stmt.keyword == 'identity':
                    identity_name = stmt.arg
                    key = f"{mod_clean}:{identity_name}"
                    self.identity_map[key] = stmt
                    base_names = self._extract_base_identity(stmt)
                    self.identity_bases[key] = base_names

    def _extract_base_identity(self, identity_stmt: Any) -> List[str]:
        bases = []
        if not hasattr(identity_stmt, 'substmts'): return bases
        for sub in identity_stmt.substmts:
            if not hasattr(sub, 'keyword') or sub.keyword != 'base': continue
            base_ref = sub.arg if hasattr(sub, 'arg') else None
            if base_ref:
                bases.append(base_ref)
        return bases

class EnhancedLeafrefResolver:
    def __init__(self, modules: Dict[str, Any], class_paths: Dict[str, URIRef], ex: Namespace):
        self.modules = modules
        self.class_paths = class_paths
        self.ex = ex
        self.xpath_cache: Dict[str, Optional[Tuple[str, URIRef, str]]] = {}

    def is_leafref(self, type_stmt: Any) -> bool:
        return getattr(type_stmt, 'arg', None) == 'leafref'

    def extract_xpath_path(self, leafref_type: Any) -> Optional[str]:
        if not hasattr(leafref_type, 'substmts'): return None
        for sub in leafref_type.substmts:
            if hasattr(sub, 'keyword') and sub.keyword == 'path':
                return sub.arg if hasattr(sub, 'arg') else None
        return None

    def resolve_leafref_target(self, leafref_type: Any, context_path: str) -> Optional[Tuple[str, URIRef, str]]:
        xpath_path = self.extract_xpath_path(leafref_type)
        if not xpath_path: return None
        cache_key = f"{context_path}::{xpath_path}"
        if cache_key in self.xpath_cache:
            cached = self.xpath_cache[cache_key]
            if cached: return cached
            return None

        if hasattr(leafref_type, 'i_leafref_ptr') and leafref_type.i_leafref_ptr:
            target_class_node = getattr(leafref_type.i_leafref_ptr, 'parent', None)
            if target_class_node:
                target_path = self._build_path_from_node(target_class_node)
                if target_path in self.class_paths:
                    result = (target_path, self.class_paths[target_path], xpath_path)
                    self.xpath_cache[cache_key] = result
                    return result

        resolved = self._resolve_xpath_manually(xpath_path, context_path)
        if resolved: 
            result = (*resolved, xpath_path)
            self.xpath_cache[cache_key] = result
            return result
        
        self.xpath_cache[cache_key] = None
        return None

    def _build_path_from_node(self, node: Any) -> str:
        path_parts = []
        current = node
        module_name = None
        while current:
            if hasattr(current, 'keyword') and current.keyword in ('module', 'submodule'):
                module_name = current.arg if hasattr(current, 'arg') else None
                break
            if hasattr(current, 'arg') and current.arg: 
                if hasattr(current, 'keyword') and current.keyword in ('choice', 'case'):
                    pass  # skip — flatten choice/case out of path
                else:
                    path_parts.insert(0, current.arg)
            current = getattr(current, 'parent', None)
            
        if module_name and path_parts: 
            return '/' + module_name + '/' + '/'.join(path_parts)
        elif path_parts: 
            return '/' + '/'.join(path_parts)
        return '/'

    def _resolve_xpath_manually(self, xpath: str, context_path: str) -> Optional[Tuple[str, URIRef]]:
        clean_xpath = self._clean_xpath(xpath)
        if clean_xpath.startswith('/'): return self._resolve_absolute_path(clean_xpath)
        if '../' in clean_xpath: return self._resolve_relative_path(clean_xpath, context_path)
        if 'current()' in clean_xpath: return self._resolve_current_path(clean_xpath, context_path)
        return None

    def _clean_xpath(self, xpath: str) -> str:
        cleaned = re.sub(r'[a-zA-Z0-9_-]+:', '', xpath)
        cleaned = re.sub(r'\[.*?\]', '', cleaned)
        cleaned = cleaned.replace('current()', '')
        cleaned = re.sub(r'/+', '/', cleaned)
        return cleaned.strip()

    def _resolve_absolute_path(self, xpath: str) -> Optional[Tuple[str, URIRef]]:
        parts = [p for p in xpath.split('/') if p]
        
        for i in range(len(parts), 0, -1):
            candidate_path = '/' + '/'.join(parts[:i])
            if candidate_path in self.class_paths: 
                return (candidate_path, self.class_paths[candidate_path])
                
            for registered_path in self.class_paths.keys():
                if registered_path.endswith(candidate_path):
                    return (registered_path, self.class_paths[registered_path])
                    
        return None

    def _resolve_relative_path(self, xpath: str, context_path: str) -> Optional[Tuple[str, URIRef]]:
        up_count = xpath.count('../')
        context_parts = [p for p in context_path.split('/') if p]
        
        base_parts = context_parts[:-up_count] if up_count > 0 and up_count <= len(context_parts) else []
        remaining = xpath.replace('../', '')
        remaining_parts = [p for p in remaining.split('/') if p]
        full_parts = base_parts + remaining_parts
        
        for i in range(len(full_parts), 0, -1):
            candidate_path = '/' + '/'.join(full_parts[:i])
            if candidate_path in self.class_paths:
                return (candidate_path, self.class_paths[candidate_path])
                
            suffix_parts = full_parts[1:i] if len(full_parts) > 1 else full_parts[:i]
            if not suffix_parts: 
                continue
            
            candidate_suffix = '/' + '/'.join(suffix_parts)
            
            for registered_path, uri in self.class_paths.items():
                if registered_path.endswith(candidate_suffix):
                    return (registered_path, uri)
                    
        return None

    def _resolve_current_path(self, xpath: str, context_path: str) -> Optional[Tuple[str, URIRef]]:
        cleaned = xpath.replace('current()', '').strip('/')
        if cleaned.startswith('../'): return self._resolve_relative_path(cleaned, context_path)
        context_parts = [p for p in context_path.split('/') if p]
        remaining_parts = [p for p in cleaned.split('/') if p]
        full_parts = context_parts + remaining_parts
        for i in range(len(full_parts), 0, -1):
            candidate_path = '/' + '/'.join(full_parts[:i])
            if candidate_path in self.class_paths:
                return (candidate_path, self.class_paths[candidate_path])
        return None

class GroupingResolver:
    def __init__(self, modules: Dict[str, Any]):
        self.modules = modules
        self.groupings: Dict[str, Any] = {}
        self._collect_all_groupings()

    def _collect_all_groupings(self) -> None:
        for module_name, module in self.modules.items():
            mod_clean = extract_module_name(module_name)
            if hasattr(module, 'substmts'):
                for stmt in module.substmts:
                    if hasattr(stmt, 'keyword') and stmt.keyword == 'grouping':
                        group_name = stmt.arg
                        self.groupings[f"{mod_clean}:{group_name}"] = stmt
            if hasattr(module, 'i_groupings') and module.i_groupings:
                for group_name, group_stmt in module.i_groupings.items():
                    self.groupings[f"{mod_clean}:{group_name}"] = group_stmt

    def get_grouping(self, grouping_name: str, target_module: str) -> Optional[Any]:
        clean_name = grouping_name.split(':')[-1]
        key = f"{target_module}:{clean_name}"
        return self.groupings.get(key)

    def get_grouping_children(self, grouping_name: str, target_module: str) -> List[Tuple[str, Any, str]]:
        clean_name = grouping_name.split(':')[-1]
        key = f"{target_module}:{clean_name}"
        grouping = self.groupings.get(key)
        
        if not grouping or not hasattr(grouping, 'substmts'): return []
        children = []
        for sub in grouping.substmts:
            if hasattr(sub, 'keyword') and hasattr(sub, 'arg'):
                if sub.keyword in ('leaf', 'leaf-list', 'container', 'list', 'choice', 'rpc', 'notification', 'action', 'uses', 'anydata', 'anyxml'):
                    children.append((sub.arg, sub, sub.keyword))
        return children

    def get_grouping_description(self, grouping_name: str, target_module: str) -> Optional[str]:
        clean_name = grouping_name.split(':')[-1]
        key = f"{target_module}:{clean_name}"
        grouping = self.groupings.get(key)
        
        if not grouping or not hasattr(grouping, 'substmts'): return None
        for sub in grouping.substmts:
            if hasattr(sub, 'keyword') and sub.keyword == 'description':
                return sub.arg if hasattr(sub, 'arg') else None
        return None

class GroupingContextTracker:
    def __init__(self):
        self.uses_stack: List[Tuple[str, str]] = []
        self.expanded_uses: Set[str] = set()

    def push_grouping_context(self, grouping_name: str, context_path: str) -> None:
        context_id = f"{grouping_name}@{context_path}"
        if context_id not in self.expanded_uses:
            self.uses_stack.append((grouping_name, context_path))
            self.expanded_uses.add(context_id)

    def pop_grouping_context(self) -> Optional[Tuple[str, str]]:
        if self.uses_stack: return self.uses_stack.pop()
        return None

    def is_circular_reference(self, grouping_name: str) -> bool:
        return any(name == grouping_name for name, _ in self.uses_stack)

class YANGToOWL:
    def __init__(self, yang_dir: str, base_uri: str = "http://example.org/ontology/", raw_mode: bool = False,
                 features: Optional[Dict[str, Set[str]]] = None):
        self.yang_dir = Path(yang_dir)
        # supported features per module (pyang --features semantics); None or an unlisted module: all
        self.features = features
        self._feature_cache: Dict[str, bool] = {}
        self.base_uri = base_uri.rstrip('/')
        self.raw_mode = raw_mode
        self.ex = Namespace(self.base_uri + '/')
        self.resolver = YANGDependencyResolver(self.yang_dir)
        self.type_resolver = YANGTypeResolver()
        # Leaf properties are shared by leaf name (self.ex[name]), so one property can come from
        # current and deprecated YANG leaves. Record each contributing leaf's status and mark the
        # property owl:deprecated only if all of them are deprecated/obsolete (see _apply_leaf_deprecation).
        self.leaf_deprecation: Dict[URIRef, List[bool]] = {}
        # Same for config false: leaf property -> state flag of each contributing leaf (see _apply_leaf_state).
        self.leaf_state: Dict[URIRef, List[bool]] = {}
        self.xpath_translated = 0      # must/when -> sh:sparql
        # must/when translated at the end (_resolve_pending_xpath), when every class and link exists:
        # augment/case 'when', and node must/when that need multi-step or absolute paths.
        self.pending_xpath: List[Dict[str, Any]] = []
        self.xpath_untranslated = 0    # must/when kept as ex:yangMust / ex:yangWhen annotations
        # Leaf property -> effective YANG units of each contributing leaf (None = no units).
        self.leaf_units: Dict[URIRef, List[Optional[str]]] = {}
        # Inline (non-typedef) enumerations: (module, leaf name, enum values) -> enum class URI,
        # and per leaf property the (enum class, SHACL shape) pairs it was given (see _resolve_inline_enum_conflicts).
        self.inline_enum_classes: Dict[Tuple[str, str, Tuple[str, ...]], URIRef] = {}
        self.inline_enum_props: Dict[URIRef, Set[Tuple[URIRef, URIRef]]] = {}
        # Leaf name -> property name for the kind that does not keep the shared name (see _plan_leaf_kind_split),
        # and the kinds actually seen per leaf name while processing (cross-check of the plan).
        self.leaf_kind_split: Optional[Dict[Tuple[str, str], str]] = None  # set by _plan_leaf_kind_split
        self.processed_leaf_kinds: Dict[str, Set[str]] = {}
        
        # Dual Graph Architecture: Separate standard OWL and SHACL rules
        self.graph = Graph()
        self.shacl_graph = Graph()
        
        for g in (self.graph, self.shacl_graph):
            g.bind('ex', self.ex)
            g.bind('owl', OWL)
            g.bind('rdf', RDF)
            g.bind('rdfs', RDFS)
            g.bind('xsd', XSD)
            g.bind('prov', PROV)
            g.bind('sh', SH)
            
        self.processed: Set[str] = set()
        self.class_paths: Dict[str, URIRef] = {}
        self.module_prefixes: Dict[str, str] = {}
        self.augment_targets: Dict[str, Dict] = {}
        self.module_namespaces: Dict[str, str] = {}
        self.current_module_name: Optional[str] = None
        self._grouping_scope_module: Optional[str] = None  # module defining the grouping being expanded
        self.identity_resolver: Optional[IdentityResolver] = None
        self.identity_class_uris: Dict[str, URIRef] = {}
        self.leafref_resolver: Optional[EnhancedLeafrefResolver] = None
        self.grouping_resolver: Optional[GroupingResolver] = None
        self.grouping_context_tracker: Optional[GroupingContextTracker] = None
        self.grouping_class_uris: Dict[str, URIRef] = {}
        self.rpc_classes: Dict[str, URIRef] = {}
        self.feature_classes: Dict[str, URIRef] = {}
        
        self.constraint_count = 0
        # choice/case semantics (RFC 7950 7.9): (class path, choice name) -> {class, name, mandatory, outer, cases}
        self.choice_registry: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._case_stack: List[Tuple[Tuple[str, str], str, URIRef]] = []   # open (choice key, case, class)
        # child requirements that hold only while a case is present: (choice key, case, class, pred, min, label)
        self.case_requirements: List[Tuple[Tuple[str, str], str, URIRef, URIRef, int, str]] = []
        # classes with an unconditional mandatory child (a non-presence container holding one is mandatory itself)
        self.mandatory_classes: Set[URIRef] = set()
        # classes currently receiving nodes from a uses/augment with 'when': those nodes exist only when it holds
        self._when_stack: List[URIRef] = []
        self.typedef_restrictions: Dict[str, URIRef] = {}
        self.leaf_type_map: Dict[str, str] = {}
        self.enumeration_count = 0
        self.grouping_count = 0
        self.uses_count = 0
        self.leafref_resolved_count = 0
        self.leafref_unresolved_count = 0
        self.identityref_resolved_count = 0
        self.prov_paths: Dict[str, str] = {}
        self.pending_leafrefs: List[List[Any]] = []
        self.deferred_augments: List[Tuple[str, Any]] = []
        self._used_auto_prefixes: Set[str] = set()

    def _get_target_module_from_prefix(self, stmt: Any, prefix: str) -> str:
        if self.current_module_name in self.module_prefixes and self.module_prefixes[self.current_module_name] == prefix:
            return self.current_module_name
        
        root_module = getattr(stmt, 'i_module', None)
        if not root_module and hasattr(stmt, 'top'):
            root_module = stmt.top
            
        if root_module and hasattr(root_module, 'substmts'):
            # A module's own prefix refers to the module itself (e.g. 'ianahw:' inside iana-hardware).
            for sub in root_module.substmts:
                if sub.keyword == 'prefix' and getattr(sub, 'arg', None) == prefix:
                    # Return the name this converter keys the module by (derived from
                    # the file name), which can differ from the 'module' statement name.
                    for key, mod in self.resolver.modules.items():
                        if mod is root_module:
                            return extract_module_name(key)
                    own = getattr(root_module, 'arg', None)
                    if own:
                        return extract_module_name(own)
            for sub in root_module.substmts:
                if sub.keyword == 'belongs-to' and any(x.keyword == 'prefix' and x.arg == prefix for x in sub.substmts):
                    return extract_module_name(sub.arg)     # a submodule's prefix for its own module
                if sub.keyword == 'import':
                    if hasattr(sub, 'substmts'):
                        for s in sub.substmts:
                            if s.keyword == 'prefix' and hasattr(s, 'arg') and s.arg == prefix:
                                return extract_module_name(sub.arg)
                                
        return self.current_module_name

    def _is_enumeration_type(self, type_stmt: Any) -> bool:
        return getattr(type_stmt, 'arg', None) == 'enumeration'

    def _case_context(self, parent_uri: Optional[URIRef]) -> Optional[Tuple[Tuple[str, str], str, URIRef]]:
        """The case being converted, if its nodes land on parent_uri (a container/list inside the case starts
        a new class, whose children are not case-conditional)."""
        if parent_uri is not None and self._case_stack and self._case_stack[-1][2] == parent_uri:
            return self._case_stack[-1]
        return None

    def _require_child(self, parent_uri: URIRef, pred: URIRef, min_count: int, label: str, stmt: Any = None) -> int:
        """A child's minimum count on its parent class. Inside a case it is required only while that case is
        present (7.6.5, 7.9): recorded for a conditional constraint and 0 is returned (no sh:minCount).
        A node with its own 'when', or contributed by a uses/augment with 'when', exists only while that
        holds (7.21.5), so it is not required unconditionally either (0, not recorded).
        Otherwise the parent is marked as having a mandatory child and min_count is returned."""
        if parent_uri in self._when_stack or (stmt is not None and stmt.search_one('when') is not None):
            return 0
        ctx = self._case_context(parent_uri)
        if ctx is not None:
            self.case_requirements.append((ctx[0], ctx[1], parent_uri, pred, min_count, label))
            return 0
        self.mandatory_classes.add(parent_uri)
        return min_count

    def _require_instance(self, type_stmt: Any) -> bool:
        """leafref require-instance (9.9.3), from the most derived level of the typedef chain; default true."""
        for t in self._type_chain(type_stmt):
            r = t.search_one('require-instance')
            if r is not None:
                return r.arg != 'false'
        return True

    def _find_schema_child(self, node: Any, name: str) -> Optional[Any]:
        """The schema child called `name` of node (data node, choice or case), looking through choice/case
        and uses -> grouping; None if not found."""
        seen = set()
        def search(n: Any) -> Optional[Any]:
            if id(n) in seen:
                return None
            seen.add(id(n))
            for sub in getattr(n, 'substmts', []) or []:
                kw = getattr(sub, 'keyword', None)
                if kw in ('leaf', 'leaf-list', 'container', 'list', 'choice', 'case', 'anydata', 'anyxml') \
                        and sub.arg.split(':')[-1] == name:
                    return sub
                if kw in ('choice', 'case'):
                    hit = search(sub)
                    if hit is not None: return hit
                if kw == 'uses':
                    grp = getattr(sub, 'i_grouping', None) or self._resolve_uses_grouping(sub)
                    if grp is not None:
                        hit = search(grp)
                        if hit is not None: return hit
            return None
        return search(node)

    def _descendant_property_path(self, node: Any, class_path: str, nodeid: str) -> Optional[str]:
        """SPARQL property path from an instance of node's class to a descendant leaf named by a descendant
        schema node identifier (e.g. 'a/b/leaf'): containment links for containers/lists, nothing for
        choice/case steps (flattened), the leaf property last."""
        steps = [s.split(':')[-1] for s in nodeid.split('/') if s]
        path, cur, cur_path = [], node, class_path
        for i, step in enumerate(steps):
            child = self._find_schema_child(cur, step)
            if child is None:
                return None
            if i == len(steps) - 1:
                info = self._leaf_type_info(child) if child.keyword in ('leaf', 'leaf-list') else None
                if info is None:
                    return None
                path.append(f"<{self.ex[self._leaf_property_name(child.arg, self._leaf_kind(info))]}>")
            elif child.keyword in ('container', 'list'):
                path.append(f"<{self._child_link(cur_path, cur_path + '/' + step)}>")
                cur_path = f"{cur_path}/{step}"
            cur = child
        return "/".join(path)

    def _find_leaf_in(self, node: Any, name: str) -> Optional[Any]:
        """The leaf/leaf-list called `name` among the data children of node (through choice/case and
        uses -> grouping); None if not found."""
        seen = set()
        def search(n: Any) -> Optional[Any]:
            if id(n) in seen:
                return None
            seen.add(id(n))
            for sub in getattr(n, 'substmts', []) or []:
                kw = getattr(sub, 'keyword', None)
                if kw in ('leaf', 'leaf-list') and sub.arg.split(':')[-1] == name:
                    return sub
                if kw in ('choice', 'case'):
                    hit = search(sub)
                    if hit is not None: return hit
                if kw == 'uses':
                    grp = getattr(sub, 'i_grouping', None) or self._resolve_uses_grouping(sub)
                    if grp is not None:
                        hit = search(grp)
                        if hit is not None: return hit
            return None
        return search(node)

    def _find_sibling_leaf(self, stmt: Any, name: str) -> Optional[Any]:
        """The leaf/leaf-list called `name` among the data siblings of stmt (looking through choice/case,
        and uses -> grouping); None if not found."""
        parent = getattr(stmt, 'parent', None)
        while parent is not None and parent.keyword in ('choice', 'case'):
            parent = getattr(parent, 'parent', None)
        if parent is None:
            return None
        seen = set()
        def search(node: Any) -> Optional[Any]:
            if id(node) in seen:
                return None
            seen.add(id(node))
            for sub in getattr(node, 'substmts', []) or []:
                kw = getattr(sub, 'keyword', None)
                if kw in ('leaf', 'leaf-list') and sub.arg.split(':')[-1] == name:
                    return sub
                if kw in ('choice', 'case'):
                    hit = search(sub)
                    if hit is not None: return hit
                if kw == 'uses':
                    grp = getattr(sub, 'i_grouping', None) or self._resolve_uses_grouping(sub)
                    if grp is not None:
                        hit = search(grp)
                        if hit is not None: return hit
            return None
        return search(parent)

    def _resolve_uses_grouping(self, uses_stmt: Any) -> Optional[Any]:
        """Grouping statement a 'uses' refers to (pyang validation, which sets i_grouping, is not run)."""
        arg = getattr(uses_stmt, 'arg', '') or ''
        if ':' in arg:
            mod = self._get_target_module_from_prefix(uses_stmt, arg.split(':')[0])
        else:
            mod = self._get_typedef_module(uses_stmt)
        return self.grouping_resolver.get_grouping(arg, mod) if self.grouping_resolver else None

    def _xpath_identity(self, stmt: Any, ident: str) -> URIRef:
        """Identity named in a must/when XPath. An unprefixed name means the module containing the
        expression; if that module has no such identity, use the unique identity of that name among the
        modules it imports (RFC 9291 ietf-l2vpn-ntw writes 'pbb-evpn' for vpn-common:pbb-evpn)."""
        uri = self._get_identity_uri(stmt, ident)
        if ':' in ident or not self.identity_resolver:
            return uri
        own = self._get_typedef_module(stmt)
        idmap = self.identity_resolver.identity_map
        if f"{own}:{ident}" in idmap:
            return uri
        module = getattr(stmt, 'i_module', None) or getattr(stmt, 'top', None)
        imported = {extract_module_name(i.arg) for i in (module.search('import') if module is not None else [])}
        hits = [k for k in idmap if k.split(':', 1)[1] == ident and k.split(':', 1)[0] in imported]
        if len(hits) == 1:
            log.info(f"  ✓ XPath identity '{ident}' in {own} is not defined there; using {hits[0]}")
            return self.ex[f"identity/{hits[0].replace(':', '/', 1)}"]
        return uri

    def _class_path_of(self, class_uri: Optional[URIRef]) -> Optional[str]:
        if class_uri is None:
            return None
        for path, uri in self.class_paths.items():
            if uri == class_uri:
                return path
        return None

    def _child_link(self, parent_path: str, child_path: str) -> URIRef:
        """Step 8 containment property from a class to a child class: <parent path>/has<ChildCamel>."""
        child = child_path.rsplit('/', 1)[-1]
        return self.ex[parent_path.lstrip('/') + '/has' + ''.join(w.capitalize() for w in child.split('-'))]

    def _contribution_snapshot(self, class_path: str, class_uri: URIRef) -> Tuple[Set[str], Set[URIRef]]:
        """Direct child class paths and leaf properties (by rdfs:domain) of a class, to diff before/after."""
        kids = {p for p in self.class_paths if p.startswith(class_path + '/') and p.count('/') == class_path.count('/') + 1}
        props = set(self.graph.subjects(RDFS.domain, class_uri))
        return kids, props

    def _queue_contributed_when(self, stmt: Any, kind: str, ctx_path: str, class_path: str, class_uri: URIRef,
                                before: Tuple[Set[str], Set[URIRef]]) -> None:
        """'when' on an augment / case: the nodes it contributes to class_uri exist only when the condition
        holds. Queue an sh:sparql constraint on the class that reports an instance carrying any of them."""
        whens = stmt.search('when') if hasattr(stmt, 'search') else []
        if not whens:
            return
        kids, props = self._contribution_snapshot(class_path, class_uri)
        links = [self._child_link(class_path, k) for k in sorted(kids - before[0])]
        leaves = sorted(props - before[1], key=str)
        alts = [f"{{ $this <{u}> ?contributed }}" for u in links + leaves]
        owner = self._ensure_node_shape(class_uri)
        for w in whens:
            expr = " ".join(w.arg.split())
            if not alts:
                self.graph.add((class_uri, RDFS.comment, Literal(f"{kind} {stmt.arg} applies when {expr}")))
                continue
            self.pending_xpath.append(dict(
                kw='when', expr=expr, stmt=w, ctx_path=ctx_path, leaf_ctx=False, guard=" UNION ".join(alts),
                owner=owner, note_on=owner,
                message=f"YANG when on {kind} {stmt.arg}: its nodes exist only when {expr}"))

    def _resolve_pending_xpath(self) -> None:
        """Translate the queued must/when (needs the full class tree and Step 8 links); annotate the rest."""
        for item in self.pending_xpath:
            cond = None
            try:
                env = ClassTreeXPathEnv(self, item['stmt'])
                if item['leaf_ctx']:
                    ctx = XNode("?cur", "$this", item['ctx_path'], True, item.get('prop'), item.get('name'))
                else:
                    ctx = XNode("$this", None, item['ctx_path'], name=env.name_of(item['ctx_path']))
                cond = XPathToSparql(item['expr'], env, ctx).translate()
            except XPathToSparql.Unsupported as e:
                log.debug(f"  {item['kw']} '{item['expr']}' not translated: {e}")
            if cond is not None:
                bn = BNode()
                self.shacl_graph.add((item['owner'], SH.sparql, bn))
                self.shacl_graph.add((bn, RDF.type, SH.SPARQLConstraint))
                self.shacl_graph.add((bn, SH.message, Literal(item['message'])))
                guard = item['guard']
                self.shacl_graph.add((bn, SH.select, Literal(
                    "SELECT $this WHERE {\n" + (f"  {guard}\n" if guard else "") + f"  FILTER(!({cond}))\n}}")))
                self.shacl_graph.add((bn, self.ex.yangExpression, Literal(f"{item['kw']} {item['expr']}")))
                tag = item['stmt'].search_one('error-app-tag')
                if tag is not None:
                    self.shacl_graph.add((bn, self.ex.errorAppTag, Literal(tag.arg)))
                self.xpath_translated += 1
            else:
                if item['note_on'] is not None:
                    self.shacl_graph.add((item['note_on'], self.ex.yangMust if item['kw'] == 'must' else self.ex.yangWhen,
                                          Literal(item['expr'])))
                self.xpath_untranslated += 1
        self.pending_xpath = []

    def _sibling_property(self, stmt: Any, name: str) -> Optional[URIRef]:
        sib = self._find_sibling_leaf(stmt, name)
        if sib is None:
            # A node defined in a grouping only meets its siblings where the grouping is used (e.g.
            # optical-cable vs cable-type); fall back to the flat property name when it is unambiguous.
            parent = getattr(stmt, 'parent', None)
            while parent is not None and parent.keyword in ('choice', 'case'):
                parent = getattr(parent, 'parent', None)
            split = self.leaf_kind_split or {}
            if parent is not None and parent.keyword == 'grouping' and (name, 'object') not in split and (name, 'datatype') not in split:
                return self.ex[name]
            return None
        info = self._leaf_type_info(sib)
        kind = self._leaf_kind(info) if info is not None else 'datatype'
        return self.ex[self._leaf_property_name(sib.arg, kind)]

    def _process_xpath_constraints(self, stmt: Any, uri: URIRef, parent_uri: Optional[URIRef] = None,
                                   prop_shape: Optional[URIRef] = None, link_uri: Optional[URIRef] = None) -> None:
        """YANG must/when -> SHACL. A translatable expression (see XPathToSparql) becomes a sh:sparql
        constraint that reports the node when it is present but the condition is false:
          leaf L (property uri) of class P: on P's NodeShape, $this = the P instance, ?cur = L's value;
          container/list C (class uri) linked from its parent by link_uri: on C's NodeShape, the parent
          instance is ?p. Untranslatable expressions are kept as ex:yangMust / ex:yangWhen annotations on
        the leaf's property shape or the container's NodeShape (not enforced)."""
        is_leaf = getattr(stmt, 'keyword', None) in ('leaf', 'leaf-list', 'anydata', 'anyxml')
        for sub in getattr(stmt, 'substmts', []) or []:
            kw = getattr(sub, 'keyword', None)
            if kw not in ('must', 'when') or not getattr(sub, 'arg', None):
                continue
            expr = " ".join(sub.arg.split())
            err = sub.search_one('error-message')
            message = err.arg if err is not None else (
                f"YANG {kw} on {stmt.arg}: " + ("must hold" if kw == 'must' else "node exists only when") + f" {expr}")
            if is_leaf and parent_uri is not None:
                guard, owner = f"$this <{uri}> ?cur .", self._ensure_node_shape(parent_uri)
                # leafref leaves have no named property shape; annotate the parent's NodeShape instead
                note_on = prop_shape if prop_shape is not None and (prop_shape, RDF.type, SH.PropertyShape) in self.shacl_graph else owner
            elif not is_leaf and parent_uri is not None and link_uri is not None:
                guard, owner = f"?p <{link_uri}> $this .", self._ensure_node_shape(uri)
                note_on = owner
            else:
                guard = owner = note_on = None
            cond = None
            if owner is not None:
                try:
                    env = SiblingXPathEnv(self, stmt, sub)
                    ctx = (XNode("?cur", "$this", 'PARENT', True, uri, stmt.arg) if is_leaf
                           else XNode("$this", "?p", 'CTX', name=stmt.arg))
                    cond = XPathToSparql(expr, env, ctx).translate()
                except XPathToSparql.Unsupported as e:
                    log.debug(f"  {kw} '{expr}' on {stmt.arg}: retry with path resolution at the end ({e})")
            if cond is None and owner is not None:
                # Multi-step / absolute paths need the whole class tree: retry in _resolve_pending_xpath.
                ctx_path = self._class_path_of(parent_uri) if is_leaf else self._class_path_of(uri)
                if ctx_path is not None:
                    self.pending_xpath.append(dict(
                        kw=kw, expr=expr, stmt=sub, message=message, ctx_path=ctx_path, leaf_ctx=is_leaf,
                        prop=uri if is_leaf else None, name=stmt.arg,
                        guard=f"$this <{uri}> ?cur ." if is_leaf else "",
                        owner=owner if is_leaf else self._ensure_node_shape(uri), note_on=note_on))
                    if kw == 'when' and not is_leaf:
                        self.graph.add((uri, RDFS.comment, Literal(f"Conditional: exists when {expr}")))
                    continue
            if cond is not None:
                bn = BNode()
                self.shacl_graph.add((owner, SH.sparql, bn))
                self.shacl_graph.add((bn, RDF.type, SH.SPARQLConstraint))
                self.shacl_graph.add((bn, SH.message, Literal(message)))
                self.shacl_graph.add((bn, SH.select, Literal(f"SELECT $this WHERE {{\n  {guard}\n  FILTER(!({cond}))\n}}")))
                self.shacl_graph.add((bn, self.ex.yangExpression, Literal(f"{kw} {expr}")))
                tag = sub.search_one('error-app-tag')
                if tag is not None:
                    self.shacl_graph.add((bn, self.ex.errorAppTag, Literal(tag.arg)))
                self.xpath_translated += 1
            else:
                if note_on is not None:
                    self.shacl_graph.add((note_on, self.ex.yangMust if kw == 'must' else self.ex.yangWhen, Literal(expr)))
                self.xpath_untranslated += 1
            if kw == 'when' and not is_leaf:
                # container/list classes are per-path, so the condition can document the class itself
                self.graph.add((uri, RDFS.comment, Literal(f"Conditional: exists when {expr}")))

    def _get_stmt_prefix(self, stmt: Any) -> str:
        if hasattr(stmt, 'i_module') and stmt.i_module:
            if hasattr(stmt.i_module, 'i_prefix'): return stmt.i_module.i_prefix
            if hasattr(stmt.i_module, 'prefix'): return stmt.i_module.prefix
        if hasattr(stmt, 'top') and stmt.top:
            if hasattr(stmt.top, 'i_prefix'): return stmt.top.i_prefix
            prefix_stmt = stmt.top.search_one('prefix')
            if prefix_stmt: return prefix_stmt.arg
        if self.current_module_name in self.module_prefixes:
            return self.module_prefixes[self.current_module_name]
        return "ex"

    def _get_prov_segment(self, stmt: Any) -> str:
        if not hasattr(stmt, 'arg') or not hasattr(stmt, 'keyword'): return ""
        prefix = self._get_stmt_prefix(stmt)
        return f"{prefix}:{stmt.arg}?{stmt.keyword}"

    def is_leafref(self, type_stmt: Any) -> bool:
        return getattr(type_stmt, 'arg', None) == 'leafref'

    def _normalize_path(self, path: str) -> str:
        if not path: return "/"
        clean_path = re.sub(r'[a-zA-Z0-9_-]+:', '', path)
        clean_path = re.sub(r'/+', '/', clean_path)
        clean_path = '/' + clean_path.lstrip('/')
        parts = [p for p in clean_path.split('/') if p]
        
        known_modules = {extract_module_name(m) for m in self.resolver.modules.keys()}
        
        if self.current_module_name and parts:
            if parts[0] in known_modules:
                return clean_path
            return '/' + self.current_module_name + clean_path
        return clean_path

    def _get_identity_uri(self, stmt: Any, identity_name: str) -> URIRef:
        clean_name = identity_name.split(':')[-1]
        target_mod = self._grouping_scope_module or self.current_module_name
        if ':' in identity_name:
            # Prefixed base: resolve via the imports of the module that contains stmt.
            prefix = identity_name.split(':')[0]
            target_mod = self._get_target_module_from_prefix(stmt, prefix)
        else:
            # Unprefixed base refers to an identity in the module that contains stmt
            # (e.g. a typedef from another module used here).
            own = self._get_typedef_module(stmt)
            if own and own != 'unknown':
                target_mod = own
        return self.ex[f"identity/{target_mod}/{clean_name}"]

    def _get_grouping_uri(self, stmt: Any, grouping_name: str) -> URIRef:
        clean_name = grouping_name.split(':')[-1]
        target_mod = self._grouping_scope_module or self.current_module_name
        if ':' in grouping_name:
            prefix = grouping_name.split(':')[0]
            target_mod = self._get_target_module_from_prefix(stmt, prefix)
        return self.ex[f"grouping/{target_mod}/{clean_name}"]

    def _get_typedef_module(self, typedef_stmt: Any) -> str:
        if hasattr(typedef_stmt, 'i_module') and typedef_stmt.i_module:
            return extract_module_name(typedef_stmt.i_module.arg)
            
        current = getattr(typedef_stmt, 'parent', None)
        while current:
            if hasattr(current, 'keyword') and current.keyword in ('module', 'submodule'):
                return extract_module_name(current.arg)
            current = getattr(current, 'parent', None)
            
        return self.current_module_name or 'unknown'
    
    def convert(self, main_module: str, output_file: str) -> None:
        log.info("=" * 70)
        log.info("YANG to OWL Converter v4.7.35 (Prefix Fix & Augment Provenance)")
        log.info("=" * 70)

        if self.leaf_kind_split is None:
            self.leaf_kind_split = self._plan_leaf_kind_split(main_module)
        self._build_core(main_module)
        self._finish(output_file)

    def _plan_leaf_kind_split(self, main_module: str) -> Dict[Tuple[str, str], str]:
        """Run Steps 1-12 once on a scratch converter (nothing is written) to see which leaf names are
        actually processed with both object- and literal-valued leaves. A static scan of the YANG is not
        enough: it also sees leaves in statements the converter never processes (e.g. ieee802-dot1q-types
        port-ref), which would rename a property the ABox uses. For each such name the kind in
        SHARED_LEAF_PROPERTY_KIND (default datatype) keeps ex:<name>; the other kind gets ex:<name>-ref
        (object) or ex:<name>-value (datatype)."""
        dry = YANGToOWL(str(self.yang_dir), self.base_uri, raw_mode=self.raw_mode, features=self.features)
        dry.leaf_kind_split = {}
        was_disabled = log.disabled
        log.disabled = True
        try:
            dry._build_core(main_module)
        finally:
            log.disabled = was_disabled
        names = set(dry.processed_leaf_kinds)
        split: Dict[Tuple[str, str], str] = {}
        for name, kinds in sorted(dry.processed_leaf_kinds.items()):
            if len(kinds) < 2:
                continue
            keep = SHARED_LEAF_PROPERTY_KIND.get(name, 'datatype')
            other = 'object' if keep == 'datatype' else 'datatype'
            new_name = f"{name}-ref" if other == 'object' else f"{name}-value"
            if new_name in names:
                new_name = f"{name}-{other}"
            split[(name, other)] = new_name
            log.info(f"  ✓ Leaf name '{name}' has object- and literal-valued leaves: {other} leaves use ex:{new_name}")
        return split

    def _build_core(self, main_module: str) -> None:
        """Steps 1-12: load the modules and convert them into self.graph / self.shacl_graph."""
        log.info("\n[Step 1] Loading YANG modules...")
        self.resolver.load_all_modules([main_module])

        self._register_submodules()

        log.info("[Step 1b] Applying features (if-feature) and deviations...")
        self._apply_features()
        self._apply_deviations()

        log.info("[Step 2] Initializing resolvers...")
        self.identity_resolver = IdentityResolver(self.resolver.modules)
        self.leafref_resolver = EnhancedLeafrefResolver(self.resolver.modules, self.class_paths, self.ex)
        self.grouping_resolver = GroupingResolver(self.resolver.modules)
        self.grouping_context_tracker = GroupingContextTracker()

        log.info("[Step 3] Registering module namespaces...")
        self._register_module_namespaces()
        self._record_features()
        self._record_module_metadata()
        self._register_all_typedefs()

        log.info("[Step 4] ⭐ Processing grouping definitions as OWL abstract classes...")
        self._process_grouping_definitions()

        log.info("[Step 5] Processing YANG data model...")
        sorted_modules = sorted(self.resolver.modules.items(), key=lambda x: x[0])
        for module_name, module in sorted_modules:
            log.info(f" Processing: {module_name}")
            self.current_module_name = extract_module_name(module_name)
            self._process_module(module, module_name)

        log.info("[Step 6] Processing identity hierarchies...")
        self._process_identities()

        log.info("[Step 7] Processing augmentations with uses expansion...")
        self._process_deferred_augmentations()

        log.info("[Step 8] Generating container object properties...")
        self._process_containers_for_properties()

        log.info("[Step 9] Processing imported module bases...")
        self._process_imported_module_bases()

        log.info("[Step 10] Creating SHACL Shapes for Typedefs...")
        self._create_shacl_typedef_shapes()

        log.info("[Step 11] Processing Enumeration Types...")
        self._process_enumerations()

        log.info("[Step 12] Resolving Pending Leafrefs (Pass 2)...")
        self._resolve_pending_leafrefs()

        log.info("[Step 12b] Choice/case constraints...")
        self._emit_choice_constraints()

    def _finish(self, output_file: str) -> None:
        """Steps 13-14 (pragmatics overlay unless --raw), whole-graph fix-ups, and output."""
        # ==========================================
        # --- START OF CUSTOM TBOX PATCH --- for leafref that are strings but we want to link to deicces
        # ==========================================
        if not self.raw_mode:
            log.info("[Step 13] Applying custom TBox extensions for direct URIs...")
            
            # --- NEW ADDITION: Logical Connection Property ---
            logically_connected = self.ex.logicallyConnectedTo
            self.graph.add((logically_connected, RDF.type, OWL.ObjectProperty))
            self.graph.add((logically_connected, RDFS.label, Literal("logically connected to", datatype=XSD.string)))
            self.graph.add((logically_connected, RDFS.comment, Literal("A direct logical relationship between an edge active element (e.g., ONT) and a core active element (e.g., OLT), bypassing physical cabling.", datatype=XSD.string)))
            self.graph.add((logically_connected, RDF.type, OWL.SymmetricProperty))
            
            rank_prop = self.ex["rank"]
            self.graph.add((rank_prop, RDF.type, OWL.DatatypeProperty))
            self.graph.add((rank_prop, RDFS.label, Literal("rank")))
            self.graph.add((rank_prop, RDFS.range, XSD.integer))

            base_prefix = str(self.base_uri).rstrip("/") + "/"
            ni_base_path = f"{base_prefix}ietf-network-inventory/network-inventory/"
            
            # 1. Define namespaces to match the exact Class URIs in your TBox
            cab_ns = Namespace(f"{ni_base_path}cable/")
            cabChild_ns = Namespace(f"{ni_base_path}cable/child-cable/")
            nwi_ns = Namespace(ni_base_path)
            
            # Fix: Using parent paths for ranges to match TBox Class URIs exactly
            nwiNEs_ns = Namespace(f"{ni_base_path}network-elements/")
            nwiComp_ns = Namespace(f"{ni_base_path}network-elements/network-element/components/")
            
            # Define common domains for all cable termination points
            cable_termination_domains = [
                cab_ns["a-end"], 
                cab_ns["z-end"], 
                cabChild_ns["a-end"], 
                cabChild_ns["z-end"]
            ]

            # 2. Define ex:device-ref for Passive Devices (ATBs/Enclosures)
            device_ref = self.ex["device-ref"]
            self.graph.add((device_ref, RDF.type, OWL.ObjectProperty))
            self.graph.add((device_ref, RDFS.label, Literal("device-ref")))
            self.graph.add((device_ref, RDFS.comment, Literal("Reference to a passive device (e.g. ATB or Enclosure).")))
            self.graph.add((device_ref, RDFS.range, nwi_ns["passive-device"]))
            for dom in cable_termination_domains:
                self.graph.add((device_ref, RDFS.domain, dom))

            # 3. Define Active Reference ObjectProperties (for NTDs and Exchanges)
            # This resolves the namespace mismatch by targeting the correct range classes
            #for prop_name, range_uri in [
            #    ("ne-ref", nwiNEs_ns["network-element"]),
            #    ("component-ref", nwiComp_ns["component"])
            #]:
            #    prop = self.ex[prop_name]
            #    self.graph.add((prop, RDF.type, OWL.ObjectProperty))
            #    self.graph.add((prop, RDFS.label, Literal(prop_name)))
            #    self.graph.add((prop, RDFS.range, range_uri))
            #    for dom in cable_termination_domains:
            #        self.graph.add((prop, RDFS.domain, dom))
            # A. ne-ref: Keep strict domain constraints (only for cable ends) as both the passive inventory and active currently have component-ref 
            ne_prop = self.ex["ne-ref"]
            self.graph.add((ne_prop, RDF.type, OWL.ObjectProperty))
            self.graph.add((ne_prop, RDFS.label, Literal("ne-ref")))
            self.graph.add((ne_prop, RDFS.range, nwiNEs_ns["network-element"]))
            for dom in cable_termination_domains:
                self.graph.add((ne_prop, RDFS.domain, dom))

            # B. component-ref: Remove domain constraints (globally applicable)
            # This reflects the netork inventory draft-18 promotion of component-ref to a core grouping
            comp_prop = self.ex["component-ref"]

            # WIPE any automatically inferred domains from the base parsing phase
            self.graph.remove((comp_prop, RDFS.domain, None))

            self.graph.add((comp_prop, RDF.type, OWL.ObjectProperty))
            self.graph.add((comp_prop, RDFS.label, Literal("component-ref")))
            self.graph.add((comp_prop, RDFS.range, nwiComp_ns["component"]))
            # NOTE: The loop applying RDFS.domain to cable_termination_domains has been removed.
                
            # ==========================================
            # --- STEP 14: RDF-star shortcut properties ---
            # These enable: ?device ex:hasUpstreamDevice+ ?odf  (single SPARQL line)
            # The ABoxConnectivityEnricher materialises the actual instance triples.
            # ==========================================
            log.info("[Step 14] Adding RDF-star upstream connectivity properties to TBox...")

            has_upstream_prop = self.ex["hasUpstreamDevice"]
            self.graph.add((has_upstream_prop, RDF.type, OWL.ObjectProperty))
            self.graph.add((has_upstream_prop, RDFS.label, Literal("has upstream device")))
            self.graph.add((has_upstream_prop, RDFS.comment, Literal(
                "Materialised shortcut: device at Z-end of a cable -> device at A-end (upstream). "
                "Annotated via RDF-star with ex:viaCable and ex:cableRole. "
                "Enables: ?device ex:hasUpstreamDevice+ ?odf ."
            )))

            has_downstream_prop = self.ex["hasDownstreamDevice"]
            self.graph.add((has_downstream_prop, RDF.type, OWL.ObjectProperty))
            self.graph.add((has_downstream_prop, RDFS.label, Literal("has downstream device")))
            self.graph.add((has_downstream_prop, RDFS.comment, Literal("Inverse of ex:hasUpstreamDevice.")))
            self.graph.add((has_downstream_prop, OWL.inverseOf, has_upstream_prop))

            via_cable_prop = self.ex["viaCable"]
            self.graph.add((via_cable_prop, RDF.type, OWL.ObjectProperty))
            self.graph.add((via_cable_prop, RDFS.label, Literal("via cable")))
            self.graph.add((via_cable_prop, RDFS.comment, Literal(
                "RDF-star annotation on ex:hasUpstreamDevice: the physical cable realising this hop."
            )))

            cable_role_anno_prop = self.ex["cableRole"]
            self.graph.add((cable_role_anno_prop, RDF.type, OWL.ObjectProperty))
            self.graph.add((cable_role_anno_prop, RDFS.label, Literal("cable role")))
            self.graph.add((cable_role_anno_prop, RDFS.comment, Literal(
                "RDF-star annotation on ex:hasUpstreamDevice: role/tier of the cable. "
                "Priority ascending: internal=0, drop=1, access=2, branch=3, aggregation=4, distribution=5, trunk=6."
            )))

            role_priority_prop = self.ex["rolePriority"]
            self.graph.add((role_priority_prop, RDF.type, OWL.DatatypeProperty))
            self.graph.add((role_priority_prop, RDFS.label, Literal("role priority")))
            self.graph.add((role_priority_prop, RDFS.range, XSD.integer))
            self.graph.add((role_priority_prop, RDFS.comment, Literal(
                "Numeric priority for cable role used in upstream-ascending traversal filter. "
                "Matches CABLE_RANK_MAP: internal=0, drop=1, access=2, branch=3, aggregation=4, distribution=5, trunk=6."
            )))

            # Declare each pragmatic cable role and annotate it with its numeric priority. The ABox uses these
            # *-cable roles; they are not YANG identities (ietf-nwi-passive-inventory has backbone, aggregation,
            # access, trunk, distribution, branch), so declare them here as cable-role identities (class +
            # individual, like YANG identities) and link each to its YANG counterpart where one exists.
            _nwi_pass_id_ns = Namespace(f"{str(self.base_uri).rstrip('/')}/identity/ietf-nwi-passive-inventory/")
            for role_name, priority in CABLE_RANK_MAP.items():
                role_uri = _nwi_pass_id_ns[role_name]
                self.graph.add((role_uri, RDF.type, OWL.Class))
                self.graph.add((role_uri, RDF.type, OWL.NamedIndividual))
                self.graph.add((role_uri, RDFS.label, Literal(role_name)))
                yang_role = CABLE_ROLE_YANG_IDENTITY.get(role_name)
                # Link only to identities present in this TBox (partial TBoxes omit the passive inventory).
                for sup in ("cable-role", yang_role):
                    if sup and (_nwi_pass_id_ns[sup], RDF.type, OWL.Class) in self.graph:
                        self.graph.add((role_uri, RDFS.subClassOf, _nwi_pass_id_ns[sup]))
                        self.graph.add((role_uri, RDF.type, _nwi_pass_id_ns[sup]))  # as for YANG identities
                self.graph.add((role_uri, RDFS.comment, Literal(
                    f"Pragmatic cable role (tier {priority} in CABLE_RANK_MAP)"
                    + (f"; refines YANG identity {yang_role}." if yang_role else "; no YANG cable-role identity."))))
                self.graph.add((role_uri, role_priority_prop, Literal(priority, datatype=XSD.integer)))

            log.info(f"  ✓ Added {len(CABLE_RANK_MAP)} cable-role priority annotations.")
        else:
            log.info("[Step 13 & 14] SKIPPED custom TBox extensions (--raw mode active).")

        # ==========================================
        # --- END OF CUSTOM TBOX PATCH ---
        # ==========================================
        shacl_file = str(Path(output_file).with_suffix('.shacl'))

        self._resolve_pending_xpath()
        self._resolve_inline_enum_conflicts()
        self._check_leaf_kind_scan()
        self._unify_shared_domains_ranges()
        self._apply_leaf_deprecation()
        self._apply_leaf_state()
        self._apply_leaf_units()
        self._declare_annotation_properties()
        self._bind_ontology_prefixes()
        self._autobind_missing_prefixes()
        log.info(f"\n[Output] Saving Core OWL Ontology to {output_file}...")
        self.graph.serialize(destination=output_file, format='turtle')
        log.info(f"[Output] Saving Validation SHACL Shapes to {shacl_file}...")
        self.shacl_graph.serialize(destination=shacl_file, format='turtle')
        
        log.info("\n" + "=" * 20 + " CONVERSION REPORT " + "=" * 20)
        log.info(f"✓ Ontology triples generated: {len(self.graph)}")
        log.info(f"✓ SHACL triples generated: {len(self.shacl_graph)}")
        log.info(f"✓ SHACL Shapes created: {len(self.typedef_restrictions)}")
        log.info(f"✓ Enumeration individuals created: {self.enumeration_count}")
        log.info(f"✓ must/when translated to SHACL SPARQL: {self.xpath_translated}; kept as annotations: {self.xpath_untranslated}")
        log.info(f"✓ Grouping abstract classes created: {self.grouping_count}")
        log.info(f"✓ Uses statements expanded: {self.uses_count}")
        log.info(f"✓ Leafref resolved: {self.leafref_resolved_count}")
        log.info(f"✓ Leafref unresolved: {self.leafref_unresolved_count}")
        log.info(f"✓ Identityref resolved as ObjectProperties: {self.identityref_resolved_count}")
        log.info("=" * 59 + "\n")

    def _register_module_namespaces(self) -> None:
        for module_name, module in self.resolver.modules.items():
            if hasattr(module, 'namespace'):
                ns = module.namespace
                self.module_namespaces[module_name] = ns
                prefix = module.prefix if hasattr(module, 'prefix') else module_name
                self.module_prefixes[module_name] = prefix

    def _process_grouping_definitions(self) -> None:
        if not self.grouping_resolver: return
        for key, grouping_stmt in self.grouping_resolver.groupings.items():
            mod_name, grouping_name = key.split(':', 1)
            grouping_uri = self.ex[f"grouping/{mod_name}/{grouping_name}"]
            self.graph.add((grouping_uri, RDF.type, OWL.Class))
            self.graph.add((grouping_uri, RDFS.label, Literal(grouping_name)))
            self.graph.add((grouping_uri, RDFS.comment, Literal(f"Grouping definition: {grouping_name}")))
            self.grouping_class_uris[key] = grouping_uri
            self.grouping_count += 1
            desc = self.grouping_resolver.get_grouping_description(grouping_name, mod_name)
            if desc:
                self.graph.add((grouping_uri, RDFS.comment, Literal(desc)))

    def _shape_uri_for_class(self, class_uri: URIRef) -> URIRef:
        return URIRef(str(class_uri) + "/shape")

    def _property_shape_uri(self, class_uri: URIRef, prop_name: str) -> URIRef:
        """Property shape for one leaf property on one class: <class>/shape.<prop>, next to the class's
        NodeShape <class>/shape. Leaf properties are shared by leaf name, so a shape per property name
        (the old shapes/<prop>) collected every leaf's constraints, e.g. both xsd:unsignedShort and
        xsd:decimal for 'height', and no value could satisfy it. The '.' cannot clash with a child class."""
        return URIRef(f"{class_uri}/shape.{prop_name}")

    def _ensure_node_shape(self, class_uri: URIRef) -> URIRef:
        shape_uri = self._shape_uri_for_class(class_uri)
        if (shape_uri, RDF.type, SH.NodeShape) not in self.shacl_graph:
            self.shacl_graph.add((shape_uri, RDF.type, SH.NodeShape))
            self.shacl_graph.add((shape_uri, SH.targetClass, class_uri))
            self.shacl_graph.add((shape_uri, RDFS.label, Literal(f"Shape for {class_uri.split('/')[-1]}")))
        return shape_uri
    
    def _add_property_shape(
        self,
        class_uri: URIRef,
        prop_uri: URIRef,
        *,
        datatype: Optional[URIRef] = None,
        value_class: Optional[URIRef] = None,
        min_count: Optional[int] = None,
        max_count: Optional[int] = None,
        pattern: Optional[str] = None,
        min_inclusive: Optional[Any] = None,
        max_inclusive: Optional[Any] = None,
        node_shape: Optional[URIRef] = None,
        message: Optional[str] = None,
    ) -> None:
        shape_uri = self._ensure_node_shape(class_uri)
        ps = BNode()
        self.shacl_graph.add((shape_uri, SH.property, ps))
        self.shacl_graph.add((ps, RDF.type, SH.PropertyShape))
        self.shacl_graph.add((ps, SH.path, prop_uri))

        if datatype is not None:
            self.shacl_graph.add((ps, SH.datatype, datatype))
        if value_class is not None:
            self.shacl_graph.add((ps, SH["class"], value_class))
            self.shacl_graph.add((ps, SH.nodeKind, SH.IRI))
        if node_shape is not None:
            self.shacl_graph.add((ps, SH.node, node_shape))

        if min_count is not None:
            self.shacl_graph.add((ps, SH.minCount, Literal(int(min_count), datatype=XSD.integer)))
        if max_count is not None:
            self.shacl_graph.add((ps, SH.maxCount, Literal(int(max_count), datatype=XSD.integer)))

        if pattern is not None:
            self._add_pattern(ps, pattern)
        if min_inclusive is not None:
            self.shacl_graph.add((ps, SH.minInclusive, Literal(min_inclusive)))
        if max_inclusive is not None:
            self.shacl_graph.add((ps, SH.maxInclusive, Literal(max_inclusive)))
        if message is not None:
            self.shacl_graph.add((ps, SH.message, Literal(message)))
            
    def _add_key_uniqueness_sparql(self, list_class_uri: URIRef, key_prop_uris: List[URIRef], message: str,
                                   parent_link: Optional[URIRef] = None) -> None:
        """Two entries of the list with the same key values. Scoped to one parent entry when the list has a
        parent (YANG keys are unique per parent); global for top-level lists."""
        shape_uri = self._ensure_node_shape(list_class_uri)
        sparql_bn = BNode()
        self.shacl_graph.add((shape_uri, SH.sparql, sparql_bn))

        paths = [kp if isinstance(kp, str) and not isinstance(kp, URIRef) else f"<{kp}>" for kp in key_prop_uris]
        where_self = "\n".join([f"  $this {kp} ?k{i} ." for i, kp in enumerate(paths, start=1)])
        where_other = "\n".join([f"  ?other {kp} ?k{i} ." for i, kp in enumerate(paths, start=1)])
        scope = f"\n  ?parent <{parent_link}> $this .\n  ?parent <{parent_link}> ?other ." if parent_link else ""

        query = f"""
SELECT $this WHERE {{
  $this a <{list_class_uri}> .
{where_self}
  ?other a <{list_class_uri}> .
{where_other}{scope}
  FILTER(?other != $this)
}}
""".strip()

        self.shacl_graph.add((sparql_bn, RDF.type, SH.SPARQLConstraint))
        self.shacl_graph.add((sparql_bn, SH.message, Literal(message)))
        self.shacl_graph.add((sparql_bn, SH.select, Literal(query)))


    def _process_module(self, module: Any, module_name: str) -> None:
        if not hasattr(module, 'substmts'): return
        for stmt in module.substmts:
            if not hasattr(stmt, 'keyword'): continue
            keyword = stmt.keyword
            if keyword == 'typedef': self._process_typedef(stmt)
            elif keyword == 'identity': self._process_identity(stmt)
            elif keyword == 'rpc': self._process_rpc(stmt)
            elif keyword == 'notification': self._process_notification(stmt)
            elif keyword in ('container', 'list', 'leaf', 'leaf-list', 'anydata', 'anyxml', 'choice', 'uses'):
                self._process_top_node(stmt)
            elif keyword == 'augment':
                self.deferred_augments.append((self.current_module_name, stmt))

    def _default_value(self, value: str, range_uri: Any, type_stmt: Any, src: Any) -> Any:
        """A YANG default as an RDF term of the leaf's value space: typed literal, enum individual or identity."""
        if getattr(type_stmt, 'arg', None) == 'identityref':
            return self._get_identity_uri(src, value)
        if isinstance(range_uri, URIRef):
            if str(range_uri).startswith(str(XSD)):
                if range_uri == XSD.boolean:
                    return Literal(value == 'true', datatype=XSD.boolean)
                return Literal(value, datatype=range_uri)
            if '/types/' in str(range_uri):
                return URIRef(f"{range_uri}/{value}")
        return Literal(value)

    def _process_top_node(self, stmt: Any) -> None:
        """A data definition at module level (also from a module-level uses or choice, 7.1)."""
        keyword = getattr(stmt, 'keyword', None)
        if keyword in ('uses', 'choice'):
            mpath = f"/{self.current_module_name}"
            if keyword == 'uses':
                self._process_uses_in_container(stmt, mpath, None)
            else:
                self._process_choice(stmt, mpath, None)
            return
        if keyword not in ('container', 'list', 'leaf', 'leaf-list', 'anydata', 'anyxml'):
            return
        path = self._normalize_path(f"/{stmt.arg}")
        if keyword == 'container':
            self._process_container(stmt, path)
        elif keyword == 'list':
            self._process_list(stmt, path)
        elif keyword in ('leaf', 'leaf-list'):
            self._process_leaf(stmt, path, is_leaf_list=(keyword == 'leaf-list'))
        else:
            self._process_anydata(stmt, path, None)

    def _process_other_child(self, stmt: Any, class_path: str, class_uri: URIRef, parent_prov: str) -> None:
        """Children of a container/list/case/augment/uses other than leaf/container/list/choice/uses:
        anydata / anyxml (7.10, 7.11), action (7.15) and nested notification (7.16)."""
        kw = getattr(stmt, 'keyword', None)
        if kw in ('anydata', 'anyxml'):
            self._process_anydata(stmt, f"{class_path}/{stmt.arg}", class_uri, parent_prov)
        elif kw in ('action', 'notification'):
            self._process_operation(stmt, kw, class_path, class_uri)

    def _process_anydata(self, stmt: Any, path: str, parent_uri: Optional[URIRef], parent_prov: str = "") -> None:
        """anydata / anyxml: an unknown subtree, kept as one literal (anyxml as rdf:XMLLiteral, anydata as
        rdf:JSON, its RFC 7951 encoding), with the node's cardinality and must/when."""
        if not hasattr(stmt, 'arg') or self._feature_disabled(stmt):
            return
        name = stmt.arg
        uri = self.ex[self._leaf_property_name(name, 'datatype')]
        full_prov = f"{parent_prov}/{self._get_prov_segment(stmt)}" if parent_prov else self._get_prov_segment(stmt)
        rng = RDF.XMLLiteral if stmt.keyword == 'anyxml' else URIRef(str(RDF) + "JSON")
        self.graph.add((uri, RDF.type, OWL.DatatypeProperty))
        self.graph.add((uri, RDFS.range, rng))
        self.graph.add((uri, RDFS.label, Literal(name)))
        self.graph.add((uri, PROV.wasDerivedFrom, Literal(full_prov)))
        d = stmt.search_one('description')
        if d is not None and d.arg:
            self.graph.add((uri, RDFS.comment, Literal(d.arg)))
        if parent_uri is None:
            return
        self.graph.add((uri, RDFS.domain, parent_uri))
        shape_uri = self._property_shape_uri(parent_uri, self._leaf_property_name(name, 'datatype'))
        self.shacl_graph.add((shape_uri, RDF.type, SH.PropertyShape))
        self.shacl_graph.add((shape_uri, SH.path, uri))
        self.shacl_graph.add((shape_uri, SH.datatype, rng))
        self.shacl_graph.add((shape_uri, SH.maxCount, Literal(1)))
        self._annotate_if_feature(stmt, shape_uri, self.shacl_graph)
        m = stmt.search_one('mandatory')
        if m is not None and m.arg == 'true' and self._require_child(parent_uri, uri, 1, name, stmt):
            self.shacl_graph.add((shape_uri, SH.minCount, Literal(1)))
        self.shacl_graph.add((self._ensure_node_shape(parent_uri), SH.property, shape_uri))
        self._process_xpath_constraints(stmt, uri, parent_uri, prop_shape=shape_uri)

    def _process_operation(self, stmt: Any, kind: str, class_path: str, class_uri: URIRef) -> None:
        """An action (7.15) or a notification inside a data node (7.16): a stub class like a top-level rpc /
        notification, linked to the data class it is defined on by ex:operationOf."""
        if not hasattr(stmt, 'arg') or self._feature_disabled(stmt):
            return
        uri = self.ex[f"{kind}{class_path}/{stmt.arg}"]
        self.graph.add((uri, RDF.type, OWL.Class))
        self.graph.add((uri, RDFS.label, Literal(stmt.arg)))
        self.graph.add((uri, self.ex.operationOf, class_uri))
        self._annotate_operation(stmt, uri)

    def _register_all_typedefs(self) -> None:
        """Register every module's top-level typedefs before any data tree or grouping is walked,
        so a typedef from a module that sorts later (e.g. yang:gauge64 used by ietf-interfaces)
        resolves to its real base type instead of the xsd:string fallback."""
        count = 0
        for module_name, module in self.resolver.modules.items():
            mod = extract_module_name(module_name)
            for stmt in getattr(module, 'substmts', []):
                if getattr(stmt, 'keyword', None) == 'typedef' and hasattr(stmt, 'arg'):
                    self.type_resolver.register_typedef(mod, stmt.arg, stmt)
                    count += 1
        log.info(f"  ✓ Pre-registered {count} typedefs from {len(self.resolver.modules)} modules")

    def _leaf_type_info(self, stmt: Any) -> Optional[Tuple[Any, Any, Any, str, Optional[str], bool]]:
        """(type stmt, resolved type stmt, typedef stmt, typedef module, type name, is enum typedef) for a
        leaf/leaf-list, resolving one typedef level; None if the leaf has no type."""
        type_stmt = stmt.search_one('type') if hasattr(stmt, 'search_one') else None
        if type_stmt is None:
            return None
        type_name_raw = getattr(type_stmt, 'arg', None)
        type_name_clean = type_name_raw.split(':')[-1] if type_name_raw else None
        resolved_type_stmt, typedef_stmt, is_enum_typedef = type_stmt, None, False
        if type_name_raw and ':' in type_name_raw:
            target_mod = self._get_target_module_from_prefix(stmt, type_name_raw.split(':')[0])
            typedef_stmt = self.type_resolver.typedefs.get(f"{target_mod}:{type_name_clean}")
        else:
            # An unprefixed typedef belongs to the module that defines the leaf, which differs from the
            # module being walked when the leaf comes from another module's grouping (e.g. ietf-l2-topology
            # 'type duplex-mode'); fall back to the current module as before.
            target_mod = self.current_module_name
            for mod in (self._get_typedef_module(type_stmt), self.current_module_name):
                typedef_stmt = self.type_resolver.typedefs.get(f"{mod}:{type_name_clean}")
                if typedef_stmt is not None:
                    target_mod = mod
                    break
        if typedef_stmt is not None:
            base = typedef_stmt.search_one('type')
            if base is not None:
                resolved_type_stmt = base
                is_enum_typedef = getattr(base, 'arg', '') == 'enumeration'
        return type_stmt, resolved_type_stmt, typedef_stmt, target_mod, type_name_clean, is_enum_typedef

    def _leaf_kind(self, info: Tuple[Any, Any, Any, str, Optional[str], bool]) -> str:
        """'object' or 'datatype', mirroring the property typing in _process_leaf."""
        resolved, is_enum_typedef = info[1], info[5]
        arg = getattr(resolved, 'arg', None)
        if arg in ('identityref', 'leafref', 'instance-identifier', 'enumeration') or is_enum_typedef:
            return 'object'
        if arg == 'union' and self._union_identity_bases(resolved):
            return 'object'
        return 'datatype'

    def _union_identity_bases(self, union_stmt: Any, depth: int = 0) -> Optional[List[Tuple[Any, str]]]:
        """If every member of the union (following typedefs and nested unions) is an identityref, the
        (identityref statement, base name) pairs; otherwise None. Such a union takes identity IRIs, so the
        leaf is object-valued (e.g. ietf-network-inventory component 'class': hardware-class or
        non-hardware-component-class)."""
        if depth > 10:
            return None
        bases: List[Tuple[Any, str]] = []
        for member in union_stmt.search('type'):
            t = member
            while getattr(t, 'arg', None) not in ('identityref', 'union'):
                td = self._lookup_typedef(t)
                if td is None:
                    return None          # a built-in non-identity member (string, uint32, ...)
                t = td[2].search_one('type')
                if t is None:
                    return None
            if t.arg == 'union':
                inner = self._union_identity_bases(t, depth + 1)
                if not inner:
                    return None
                bases.extend(inner)
            else:
                base = t.search_one('base')
                if base is None:
                    return None
                bases.append((t, base.arg))
        return bases or None

    def _leaf_property_name(self, name: str, kind: str) -> str:
        return (self.leaf_kind_split or {}).get((name, kind), name)

    def _check_leaf_kind_scan(self) -> None:
        """Warn if a processed leaf name ended up with both kinds although _plan_leaf_kind_split did not split it."""
        for name, ks in self.processed_leaf_kinds.items():
            if len(ks) > 1 and not any((name, k) in self.leaf_kind_split for k in ks):
                log.warning(f"  ⚠ Leaf name '{name}' has object and literal leaves but was not split (planning run disagrees)")

    def _unify_shared_domains_ranges(self) -> None:
        """Several rdfs:domain (or rdfs:range) values mean their intersection in OWL, so a property shared by
        many YANG leaves would put every subject into all of those classes. Replace them with one generated
        superclass (shared-domain/<prop>, shared-range/<prop>) that each original class is rdfs:subClassOf.
        This needs only named classes and subClassOf, so it works with Stardog's SL reasoner (no owl:unionOf).
        Several datatype ranges are widened to rdfs:Literal (SHACL keeps the per-path datatypes)."""
        base = str(self.ex)
        def is_datatype(o: Any) -> bool:
            return str(o).startswith(str(XSD)) or o == RDFS.Literal or (o, RDF.type, RDFS.Datatype) in self.graph
        props = set(self.graph.subjects(RDF.type, OWL.ObjectProperty)) | set(self.graph.subjects(RDF.type, OWL.DatatypeProperty))
        n_dom = n_rng = 0
        for p in sorted(props, key=str):
            local = str(p)[len(base):] if str(p).startswith(base) else str(p).rsplit('/', 1)[-1]
            domains = sorted(set(self.graph.objects(p, RDFS.domain)), key=str)
            if len(domains) > 1:
                sup = self.ex[f"shared-domain/{local}"]
                self.graph.add((sup, RDF.type, OWL.Class))
                self.graph.add((sup, RDFS.label, Literal(f"{local} domain")))
                self.graph.add((sup, RDFS.comment, Literal(
                    f"Generated superclass of the {len(domains)} classes that use {local}; its single rdfs:domain.")))
                for d in domains:
                    self.graph.remove((p, RDFS.domain, d))
                    self.graph.add((d, RDFS.subClassOf, sup))
                self.graph.add((p, RDFS.domain, sup))
                n_dom += 1
            ranges = sorted(set(self.graph.objects(p, RDFS.range)), key=str)
            if len(ranges) > 1:
                dts = [r for r in ranges if is_datatype(r)]
                if len(dts) == len(ranges):
                    for r in ranges:
                        self.graph.remove((p, RDFS.range, r))
                    self.graph.add((p, RDFS.range, RDFS.Literal))
                elif not dts:
                    sup = self.ex[f"shared-range/{local}"]
                    self.graph.add((sup, RDF.type, OWL.Class))
                    self.graph.add((sup, RDFS.label, Literal(f"{local} range")))
                    self.graph.add((sup, RDFS.comment, Literal(
                        f"Generated superclass of the {len(ranges)} classes that {local} can point to; its single rdfs:range.")))
                    for r in ranges:
                        self.graph.remove((p, RDFS.range, r))
                        self.graph.add((r, RDFS.subClassOf, sup))
                    self.graph.add((p, RDFS.range, sup))
                else:
                    log.warning(f"  ⚠ {p} has both class and datatype ranges; left unchanged")
                    continue
                n_rng += 1
        log.info(f"  ✓ Shared properties given a generated superclass: {n_dom} domains, {n_rng} ranges")

    def _process_typedef(self, stmt: Any) -> None:
        if hasattr(stmt, 'arg'): self.type_resolver.register_typedef(self.current_module_name, stmt.arg, stmt)

    def _process_identity(self, stmt: Any) -> None:
        if not hasattr(stmt, 'arg'): return
        name = stmt.arg
        uri = self.ex[f"identity/{self.current_module_name}/{name}"]
        prov_path = self._get_prov_segment(stmt)
        self.graph.add((uri, PROV.wasDerivedFrom, Literal(prov_path)))
        self.graph.add((uri, RDF.type, OWL.Class))
        self.graph.add((uri, RDFS.label, Literal(name)))
        self.graph.add((uri, RDF.type, OWL.NamedIndividual))
        self._annotate_if_feature(stmt, uri)

        if name in CABLE_RANK_MAP:
            rank_value = CABLE_RANK_MAP[name]
            self.graph.add((uri, self.ex.rank, Literal(rank_value, datatype=XSD.integer)))
            log.info(f"  Enriched identity {name} with rank {rank_value}")

        if hasattr(stmt, 'substmts'):
            for sub in stmt.substmts:
                if hasattr(sub, 'keyword') and sub.keyword == 'description':
                    if hasattr(sub, 'arg'):
                        self.graph.add((uri, RDFS.comment, Literal(sub.arg)))

    def _process_identities(self) -> None:
        if not self.identity_resolver: return
        for key, stmt in self.identity_resolver.identity_map.items():
            mod_name, identity_name = key.split(':', 1)
            uri = self.ex[f"identity/{mod_name}/{identity_name}"]
            base_names = self.identity_resolver.identity_bases.get(key, [])
            if base_names:
                for base_name in base_names:
                    base_uri = self._get_identity_uri(stmt, base_name)
                    self.graph.add((uri, RDFS.subClassOf, base_uri))
                    # Punning: the identity is also an *instance* of its base. An identityref value is
                    # the identity IRI, and SHACL sh:class <base> (and ?v a <base>) check rdf:type, so
                    # the class-level subClassOf alone never matched.
                    self.graph.add((uri, RDF.type, base_uri))

    def _process_choice(self, choice_stmt: Any, parent_path: str,
                    parent_uri: URIRef, parent_prov: str = "") -> None:
        """YANG choice/case (7.9): cases are not classes; their nodes are promoted to the parent class. Each
        choice is registered with the predicates each case contributes, so that _emit_choice_constraints can
        require at most one case present, at least one for a mandatory choice, and a case's mandatory nodes
        only while that case is present. A choice nested in a case depends on that case."""
        if not hasattr(choice_stmt, 'substmts') or self._feature_disabled(choice_stmt):
            return
        if parent_uri is None:
            # a choice at module level: no parent instance to constrain; its nodes are top-level nodes
            for sub in choice_stmt.substmts:
                kids = list(sub.substmts or []) if getattr(sub, 'keyword', None) == 'case' else [sub]
                for k in kids:
                    self._process_top_node(k)
            return
        key = (parent_path, choice_stmt.arg.split(':')[-1])
        dflt = choice_stmt.search_one('default')
        if dflt is not None:
            self.shacl_graph.add((self._ensure_node_shape(parent_uri), self.ex.defaultCase,
                                  Literal(f"{choice_stmt.arg}: {dflt.arg}")))
        outer = self._case_context(parent_uri)
        mand = choice_stmt.search_one('mandatory')
        entry = self.choice_registry.setdefault(key, {'class': parent_uri, 'name': key[1], 'cases': {},
                                                      'mandatory': False, 'outer': None})
        conditional = parent_uri in self._when_stack or choice_stmt.search_one('when') is not None
        entry['mandatory'] = mand is not None and mand.arg == 'true' and not conditional
        entry['outer'] = outer[:2] if outer else None
        if entry['mandatory'] and outer is None:
            self.mandatory_classes.add(parent_uri)
        for sub in choice_stmt.substmts:
            kw = getattr(sub, 'keyword', None)
            if kw == 'case':
                self._process_case(key, sub.arg, list(sub.substmts or []), sub, parent_path, parent_uri, parent_prov)
            elif kw in ('container', 'leaf', 'list', 'leaf-list', 'anydata', 'anyxml', 'choice', 'uses'):
                # shorthand: the node is its own case, named after it (7.9.2)
                self._process_case(key, sub.arg.split(':')[-1], [sub], None, parent_path, parent_uri, parent_prov)

    def _process_case(self, key: Tuple[str, str], case_name: str, children: List[Any], case_stmt: Any,
                      parent_path: str, parent_uri: URIRef, parent_prov: str = "") -> None:
        """Convert a case's nodes onto the parent class and record what they contribute to the case."""
        entry = self.choice_registry[key]
        if case_stmt is not None and self._feature_disabled(case_stmt):
            return
        before = self._contribution_snapshot(parent_path, parent_uri)
        self._case_stack.append((key, case_name, parent_uri))
        try:
            for child in children:
                kw = getattr(child, 'keyword', None)
                child_path = self._normalize_path(f"{parent_path}/{child.arg}") if getattr(child, 'arg', None) else parent_path
                if kw == 'leaf':
                    self._process_leaf(child, child_path, parent_uri, parent_prov)
                elif kw == 'leaf-list':
                    self._process_leaf_list(child, child_path, parent_uri, parent_prov)
                elif kw == 'container':
                    self._process_container(child, child_path, parent_uri, parent_prov)
                elif kw == 'list':
                    self._process_list(child, child_path, parent_uri, parent_prov)
                elif kw == 'uses':
                    self._process_uses_in_container(child, parent_path, parent_uri)
                elif kw == 'choice':
                    self._process_choice(child, parent_path, parent_uri, parent_prov)
                else:
                    self._process_other_child(child, parent_path, parent_uri, parent_prov)
        finally:
            self._case_stack.pop()
        kids, props = self._contribution_snapshot(parent_path, parent_uri)
        preds = {self._child_link(parent_path, k) for k in kids - before[0]} | (props - before[1])
        entry['cases'].setdefault(case_name, set()).update(preds)
        if case_stmt is not None and case_stmt.search('when'):
            # 'when' on a case: context node is the closest ancestor data node, i.e. the parent class
            self._queue_contributed_when(case_stmt, 'case', parent_path, parent_path, parent_uri, before)

    def _case_present(self, key: Tuple[str, str], case_name: str) -> Optional[str]:
        """SPARQL condition: some node of the case exists on $this (None for a case without data nodes)."""
        preds = sorted(self.choice_registry[key]['cases'].get(case_name, ()), key=str)
        if not preds:
            return None
        return "EXISTS { $this " + "|".join(f"<{p}>" for p in preds) + " ?caseNode }"

    def _emit_choice_constraints(self) -> None:
        """SHACL-SPARQL for every registered choice: nodes from at most one case (7.9), a mandatory choice
        has a case present (7.9.4) unless it sits in a case that is absent, and a case's mandatory nodes /
        min-elements hold while that case is present (7.6.5, 7.7.5)."""
        def add(cls: URIRef, filt: str, message: str) -> None:
            c = BNode()
            self.shacl_graph.add((self._ensure_node_shape(cls), SH.sparql, c))
            self.shacl_graph.add((c, RDF.type, SH.SPARQLConstraint))
            self.shacl_graph.add((c, SH.message, Literal(message)))
            self.shacl_graph.add((c, SH.select, Literal(f"SELECT $this WHERE {{\n  $this a <{cls}> .\n  FILTER({filt})\n}}")))
        for key, e in sorted(self.choice_registry.items()):
            present = [(c, self._case_present(key, c)) for c in sorted(e['cases'])]
            present = [(c, x) for c, x in present if x]
            cond = self._case_present(*e['outer']) if e['outer'] else None
            if len(present) > 1:
                total = " + ".join(f"IF({x}, 1, 0)" for _, x in present)
                add(e['class'], f"({total}) > 1",
                    f"Choice '{e['name']}': nodes from more than one case ({', '.join(c for c, _ in present)})")
            if e['mandatory'] and (e['outer'] is None or cond):
                none = "!(" + " || ".join(x for _, x in present) + ")" if present else "true"
                add(e['class'], none + (f" && {cond}" if cond else ""),
                    f"Mandatory choice '{e['name']}': no case is present")
        for key, case, cls, pred, n, label in self.case_requirements:
            cond = self._case_present(key, case)
            if cond is None:
                continue
            vs = [f"?v{i}" for i in range(1, n + 1)]
            distinct = " && ".join(f"{a} != {b}" for i, a in enumerate(vs) for b in vs[i + 1:])
            have = f"EXISTS {{ $this <{pred}> {', '.join(vs)} ." + (f" FILTER({distinct})" if distinct else "") + " }"
            add(cls, f"{cond} && !({have})",
                f"'{label}' is required ({n}) when case '{case}' of choice '{key[1]}' is present")

    def _process_container(self, stmt: Any, path: str, parent_uri: Optional[URIRef] = None, parent_prov: str = "") -> URIRef:
        if not hasattr(stmt, 'arg') or self._feature_disabled(stmt): return URIRef("")
        name = stmt.arg
        full_path = path
        uri = self.ex[full_path.lstrip('/')]

        current_segment = self._get_prov_segment(stmt)
        full_prov = f"{parent_prov}/{current_segment}" if parent_prov else current_segment
        
        self.prov_paths[full_path] = full_prov
        self.graph.add((uri, PROV.wasDerivedFrom, Literal(full_prov)))
        self.graph.add((uri, RDF.type, OWL.Class))
        self.graph.add((uri, RDFS.label, Literal(name)))

        is_config = True
        status_val = None
        if hasattr(stmt, 'substmts'):
            for sub in stmt.substmts:
                if hasattr(sub, 'keyword'):
                    if sub.keyword == 'description' and hasattr(sub, 'arg'): 
                        self.graph.add((uri, RDFS.comment, Literal(sub.arg)))
                    elif sub.keyword == 'config' and getattr(sub, 'arg', '') == 'false':
                        is_config = False
                    elif sub.keyword == 'status' and hasattr(sub, 'arg'):
                        status_val = sub.arg

        if self._is_state_node(not is_config, parent_uri):
            self.graph.add((uri, self.ex.isStateData, Literal(True, datatype=XSD.boolean)))
            
        if status_val in ('deprecated', 'obsolete'):
            self.graph.add((uri, OWL.deprecated, Literal(True, datatype=XSD.boolean)))

        self.class_paths[full_path] = uri
        self.processed.add(full_path)
        self._annotate_if_feature(stmt, uri)

        if hasattr(stmt, 'substmts'):
            for sub in stmt.substmts:
                if not hasattr(sub, 'keyword'): continue
                keyword = sub.keyword
                normalized_child_path = self._normalize_path(f"{full_path}/{sub.arg}") if hasattr(sub, 'arg') else full_path
                
                if keyword == 'container':
                    self._process_container(sub, normalized_child_path, uri, full_prov)
                elif keyword == 'list':
                    self._process_list(sub, normalized_child_path, uri, full_prov)
                elif keyword == 'leaf':
                    self._process_leaf(sub, normalized_child_path, uri, full_prov)
                elif keyword == 'leaf-list':
                    self._process_leaf_list(sub, normalized_child_path, uri, full_prov)
                elif keyword == 'uses':
                    self._process_uses_in_container(sub, full_path, uri)
                elif keyword == 'choice':
                    self._process_choice(sub, full_path, uri, full_prov)
                else:
                    self._process_other_child(sub, full_path, uri, full_prov)

        parent_path = full_path.rsplit('/', 1)[0]
        link_uri = None
        if parent_uri is not None and parent_path in self.class_paths:
            # the Step 8 containment property <parent-path>/has<Child> that links the parent to this class
            link_uri = self.ex[parent_path.lstrip('/') + '/has' + ''.join(w.capitalize() for w in name.split('-'))]
        # A non-presence container with a mandatory child is itself mandatory (RFC 7950 3, 7.6.5): it exists
        # whenever its parent does. A presence container is optional.
        if link_uri is not None and stmt.search_one('presence') is None and uri in self.mandatory_classes:
            if self._require_child(parent_uri, link_uri, 1, name, stmt):
                self._add_property_shape(parent_uri, link_uri, min_count=1,
                                         message=f"Container {name} holds mandatory nodes, so it must exist")
        self._process_xpath_constraints(stmt, uri, parent_uri, link_uri=link_uri)
        return uri

    def _get_inline_enum_class(self, leaf_name: str, type_stmt: Any) -> URIRef:
        """Enum class for an inline 'type enumeration' on a leaf: types/<module>/<leaf-name>, with one
        owl:NamedIndividual per enum value. Leaves with the same name and values in a module share it;
        a clash with a typedef or a different value set gets a numeric suffix."""
        module = self._get_typedef_module(type_stmt)
        values = tuple(e.arg for e in type_stmt.search('enum'))
        key = (module, leaf_name, values)
        if key in self.inline_enum_classes:
            return self.inline_enum_classes[key]
        taken = {str(u) for u in self.inline_enum_classes.values()}
        class_name, n = leaf_name, 1
        while (f"{module}:{class_name}" in self.type_resolver.typedefs
               or str(self.ex[f"types/{module}/{class_name}"]) in taken):
            n += 1
            class_name = f"{leaf_name}-{n}"
        self._create_enumeration_class(class_name, type_stmt, module)
        uri = self.ex[f"types/{module}/{class_name}"]
        self.graph.add((uri, RDFS.comment, Literal(f"Inline enumeration of leaf '{leaf_name}' in {module}")))
        self.inline_enum_classes[key] = uri
        return uri

    def _resolve_inline_enum_conflicts(self) -> None:
        """Leaf properties are shared by leaf name, so an inline-enum leaf can share its property with
        leaves of a scalar type (e.g. 'enabled': boolean elsewhere). A property cannot be both an
        ObjectProperty and a DatatypeProperty, so in that case keep it a DatatypeProperty and drop the
        enum range and SHACL class constraint (the enum class and individuals are still generated)."""
        for uri, pairs in self.inline_enum_props.items():
            if (uri, RDF.type, OWL.DatatypeProperty) not in self.graph:
                continue
            self.graph.remove((uri, RDF.type, OWL.ObjectProperty))
            for enum_cls, shape in pairs:
                self.graph.remove((uri, RDFS.range, enum_cls))
                self.shacl_graph.remove((shape, SH['class'], enum_cls))
                if (shape, SH['class'], None) not in self.shacl_graph:
                    self.shacl_graph.remove((shape, SH.nodeKind, SH.IRI))
            log.warning(f"  ⚠ {uri} is shared by inline-enum and scalar leaves; kept as DatatypeProperty "
                        f"without the enum range (enum class still generated)")

    def _is_state_node(self, own_config_false: bool, parent_uri: Optional[URIRef]) -> Optional[bool]:
        """Is this data node state (config false)? YANG inherits config from the parent, so a node is state
        if it says config false or its parent class is state. Returns None for nodes under a grouping
        definition, whose config is only known where the grouping is used."""
        if own_config_false:
            return True
        if parent_uri is None:
            return False
        if str(parent_uri).startswith(str(self.ex["grouping/"])):
            return None
        return (parent_uri, self.ex.isStateData, Literal(True, datatype=XSD.boolean)) in self.graph

    def _effective_units(self, stmt: Any, type_stmt: Any) -> Optional[str]:
        """The leaf's 'units', else the units of its typedef chain (YANG: a leaf inherits its type's units)."""
        u = stmt.search_one('units') if hasattr(stmt, 'search_one') else None
        if u is not None:
            return u.arg
        t, seen = type_stmt, 0
        while t is not None and seen < 10:
            td = self._lookup_typedef(t)
            if td is None:
                return None
            tu = td[2].search_one('units')
            if tu is not None:
                return tu.arg
            t, seen = td[2].search_one('type'), seen + 1
        return None

    def _declare_annotation_properties(self) -> None:
        """Declare the converter's metadata terms used on classes/properties as owl:AnnotationProperty
        (OWL 2 DL needs every property declared; these describe schema terms, they are not data)."""
        notes = {
            "unit": "YANG units of the leaf (only when all leaves sharing the property agree; per class see the SHACL property shape).",
            "isStateData": "YANG config false: state data (on classes per path; on a shared leaf property only if every leaf using it is state).",
            "isInstanceIdentifier": "The YANG leaf is an instance-identifier.",
            "yangPayload": "Name of a top-level node in the payload (input/output/notification content) of a YANG rpc or notification.",
            "orderedBy": "YANG ordered-by user: the order of list entries / leaf-list values is significant (RFC 7950 7.7.7); RDF keeps no order.",
            "operationOf": "The data class a YANG action or nested notification is defined on (RFC 7950 7.15, 7.16).",
            "yangExtension": "A YANG extension statement on the node: 'module:extension argument' (RFC 7950 7.19).",
            "extensionArgument": "Name of the argument of a YANG extension.",
            "yangVersion": "yang-version of the module (RFC 7950 7.1.2).",
            "yangNamespace": "XML namespace of the module (RFC 7950 7.1.3).",
            "yangPrefix": "Prefix of the module (RFC 7950 7.1.4).",
            "importsModule": "A module imported by the module (RFC 7950 7.1.5).",
            "includesSubmodule": "A submodule of the module, whose definitions are converted as the module's (RFC 7950 7.2).",
            "ifFeature": "YANG if-feature expression the node (class, SHACL property shape or identity) depends on; with --features, nodes whose expression is false are not converted.",
            "featureSupported": "Whether a YANG feature is supported in this conversion (--features; a feature's own if-features must hold).",
            "enumValue": "YANG enum value of an enumeration individual (explicit 'value', else assigned as in RFC 7950 9.6.4.2); used by XPath enum-value().",
        }
        for local, comment in notes.items():
            p = self.ex[local]
            if (None, p, None) in self.graph:
                self.graph.add((p, RDF.type, OWL.AnnotationProperty))
                self.graph.add((p, RDFS.label, Literal(local)))
                self.graph.add((p, RDFS.comment, Literal(comment)))

    def _apply_leaf_units(self) -> None:
        """ex:unit on a shared leaf property only if every contributing leaf has the same units; otherwise
        the unit is only on each class's property shape in the SHACL (<class>/shape.<prop> ex:unit ...)."""
        count = 0
        for uri, units in self.leaf_units.items():
            if units and units[0] is not None and all(x == units[0] for x in units):
                self.graph.add((uri, self.ex.unit, Literal(units[0])))
                count += 1
        log.info(f"  ✓ Leaf properties with a single ex:unit: {count}")

    def _apply_leaf_state(self) -> None:
        """Flag a shared leaf property ex:isStateData only if every contributing leaf is state (config false).
        Whether one schema path is state is carried by its container/list class."""
        count = 0
        for uri, flags in self.leaf_state.items():
            if flags and all(flags):
                self.graph.add((uri, self.ex.isStateData, Literal(True, datatype=XSD.boolean)))
                count += 1
        log.info(f"  ✓ Leaf properties marked ex:isStateData (all contributing leaves are state): {count}")

    def _apply_leaf_deprecation(self) -> None:
        """Mark a shared leaf property owl:deprecated only if every YANG leaf mapped to it is
        deprecated/obsolete. Deprecation of a single schema path is carried by its container/list class."""
        count = 0
        for uri, flags in self.leaf_deprecation.items():
            if flags and all(flags):
                self.graph.add((uri, OWL.deprecated, Literal(True, datatype=XSD.boolean)))
                count += 1
        log.info(f"  ✓ Leaf properties marked owl:deprecated (all contributing leaves deprecated): {count}")

    def _process_list(self, stmt: Any, path: str, parent_uri: Optional[URIRef] = None, parent_prov: str = "") -> None:
        if not hasattr(stmt, 'arg') or self._feature_disabled(stmt): return
        name = stmt.arg
        full_path = path
        uri = self.ex[full_path.lstrip('/')]

        current_segment = self._get_prov_segment(stmt)
        full_prov = f"{parent_prov}/{current_segment}" if parent_prov else current_segment
        
        self.graph.add((uri, RDF.type, OWL.Class))
        self.graph.add((uri, RDFS.label, Literal(name)))
        self.graph.add((uri, PROV.wasDerivedFrom, Literal(full_prov)))

        self.class_paths[full_path] = uri
        self.prov_paths[full_path] = full_prov
        self._annotate_if_feature(stmt, uri)
        ob = stmt.search_one('ordered-by')
        if ob is not None and ob.arg == 'user':
            # 7.7.7: entry order is significant (set by the user); RDF has no order, so it is recorded only
            self.graph.add((uri, self.ex.orderedBy, Literal('user')))
        key_names = []
        is_config = True

        if hasattr(stmt, 'substmts'):
            for sub in stmt.substmts:
                if sub.keyword == 'description' and hasattr(sub, 'arg'):
                    self.graph.add((uri, RDFS.comment, Literal(sub.arg)))
                elif sub.keyword == 'config' and getattr(sub, 'arg', '') == 'false':
                    is_config = False
                elif sub.keyword == 'key' and hasattr(sub, 'arg'):
                    key_names = sub.arg.split()
                elif sub.keyword == 'status' and getattr(sub, 'arg', '') in ('deprecated', 'obsolete'):
                    self.graph.add((uri, OWL.deprecated, Literal(True, datatype=XSD.boolean)))

        if self._is_state_node(not is_config, parent_uri):
            self.graph.add((uri, self.ex.isStateData, Literal(True, datatype=XSD.boolean)))

        if parent_uri:
            prop_uri = self.ex[f"has_{name}"]
            self.graph.add((prop_uri, RDF.type, OWL.ObjectProperty))
            self.graph.add((prop_uri, RDFS.label, Literal(f"has {name}")))
            self.graph.add((prop_uri, RDFS.domain, parent_uri))
            self.graph.add((prop_uri, RDFS.range, uri))

        if hasattr(stmt, 'substmts'):
            for sub in stmt.substmts:
                if not hasattr(sub, 'keyword'): continue
                normalized_child_path = f"{full_path}/{sub.arg}" if hasattr(sub, 'arg') and sub.arg else full_path
                
                if sub.keyword == 'leaf':
                    self._process_leaf(sub, normalized_child_path, uri, full_prov)
                elif sub.keyword == 'leaf-list':
                    self._process_leaf(sub, normalized_child_path, uri, full_prov, is_leaf_list=True)
                elif sub.keyword == 'container':
                    self._process_container(sub, normalized_child_path, uri, full_prov)
                elif sub.keyword == 'list':
                    self._process_list(sub, normalized_child_path, uri, full_prov)
                elif sub.keyword == 'choice':
                    self._process_choice(sub, full_path, uri, full_prov)
                elif sub.keyword == 'uses':
                    self._process_uses_in_container(sub, full_path, uri)
                else:
                    self._process_other_child(sub, full_path, uri, full_prov)

        parent_path = full_path.rsplit('/', 1)[0]
        parent_link = self._child_link(parent_path, full_path) if (parent_uri is not None and parent_path in self.class_paths) else None

        if key_names:
            # The key leaves' actual properties: leaf properties are flat (ex:<name>, or the -ref/-value
            # split), not path-based. (<list path>/<key> was never declared, so every instance failed the
            # 'key required' shape and the uniqueness query matched nothing.)
            key_uris = []
            for k in key_names:
                leaf = self._find_leaf_in(stmt, k.split(':')[-1])
                info = self._leaf_type_info(leaf) if leaf is not None else None
                if info is None:
                    log.warning(f"  ⚠ key leaf '{k}' of list {name} not found; using ex:{k}")
                    key_uris.append(self.ex[k.split(':')[-1]])
                else:
                    key_uris.append(self.ex[self._leaf_property_name(leaf.arg, self._leaf_kind(info))])
            # 1. OWL key: owl:hasKey is global (equal key values => same individual), but a YANG key is unique
            #    only within one parent entry (tp-id "port_1" on two nodes is fine). Only top-level lists get it.
            if parent_link is None:
                current_node = BNode()
                self.graph.add((uri, OWL.hasKey, current_node))
                for i, key_uri in enumerate(key_uris):
                    self.graph.add((current_node, RDF.first, key_uri))
                    if i < len(key_uris) - 1:
                        next_node = BNode()
                        self.graph.add((current_node, RDF.rest, next_node))
                        current_node = next_node
                    else:
                        self.graph.add((current_node, RDF.rest, RDF.nil))
            
            # 2. Add SHACL property shapes for keys (presence)
            for k, key_uri in zip(key_names, key_uris):
                self._add_property_shape(
                    uri,
                    key_uri,
                    min_count=1,
                    max_count=1,
                    message=f"List key '{k}' is required"
                )
            
            # 3. Add SHACL uniqueness constraint
            self._add_key_uniqueness_sparql(
                uri,
                key_uris,
                parent_link=parent_link,
                message=f"Duplicate key combination in list {name}"
            )

        # unique (7.8.3): the combined values of the named descendant leaves are unique among the entries
        # (of one parent entry) that have all of them
        for u in stmt.search('unique'):
            paths = [self._descendant_property_path(stmt, full_path, nid) for nid in u.arg.split()]
            if None in paths:
                log.warning(f"  ⚠ unique '{u.arg}' of list {name}: a node was not found; not enforced")
                continue
            self._add_key_uniqueness_sparql(uri, paths, parent_link=parent_link,
                                            message=f"Duplicate unique ({' '.join(u.arg.split())}) values in list {name}")

        # min-elements / max-elements (7.7.5-6) count the entries under one parent
        if parent_link is not None:
            mine = int(stmt.search_one('min-elements').arg) if stmt.search_one('min-elements') is not None else 0
            maxs = stmt.search_one('max-elements')
            maxe = int(maxs.arg) if maxs is not None and maxs.arg != 'unbounded' else 0
            need = self._require_child(parent_uri, parent_link, mine, name, stmt) if mine else 0
            if need or maxe:
                self._add_property_shape(parent_uri, parent_link, min_count=need or None, max_count=maxe or None,
                                         message=f"List {name}: {mine} to {maxe or 'unbounded'} entries")

        # must/when on the list itself (same handling as containers)
        self._process_xpath_constraints(stmt, uri, parent_uri, link_uri=parent_link)


    def _process_leaf(self, stmt: Any, path: str, parent_uri: Optional[URIRef] = None, parent_prov: str = "", is_leaf_list: bool = False) -> None:
        if not hasattr(stmt, 'arg') or self._feature_disabled(stmt): return
        name = stmt.arg
        full_path = path
        current_segment = self._get_prov_segment(stmt)
        full_prov = f"{parent_prov}/{current_segment}" if parent_prov else current_segment

        info = self._leaf_type_info(stmt)
        if info is None:
            self.graph.add((self.ex[name], PROV.wasDerivedFrom, Literal(full_prov)))
            return
        type_stmt, resolved_type_stmt, typedef_stmt, target_mod, type_name_clean, is_enum_typedef = info
        is_union = getattr(resolved_type_stmt, 'arg', None) == 'union'

        # Leaf properties are shared by leaf name (flat ex:<name>, which the ABox and pragmatics layer rely
        # on). If a name is used by both object-valued and literal-valued leaves, one kind gets its own
        # property (<name>-ref / <name>-value) so no property is both an Object- and DatatypeProperty.
        prop_name = self._leaf_property_name(name, self._leaf_kind(info))
        uri = self.ex[prop_name]
        self.processed_leaf_kinds.setdefault(name, set()).add(self._leaf_kind(info))
        self.graph.add((uri, PROV.wasDerivedFrom, Literal(full_prov)))

        # 1. Determine Range/Datatype URI
        range_uri = None
        if hasattr(resolved_type_stmt, 'arg') and resolved_type_stmt.arg == 'identityref':
            base_identity = None
            if hasattr(resolved_type_stmt, 'substmts'):
                for sub in resolved_type_stmt.substmts:
                    if hasattr(sub, 'keyword') and sub.keyword == 'base':
                        base_identity = sub.arg  # keep prefix so the defining module can be resolved
                        break
            self.identityref_resolved_count += 1
            self.graph.add((uri, RDF.type, OWL.ObjectProperty))
            if base_identity:
                range_uri = self._get_identity_uri(resolved_type_stmt, base_identity)
                self.graph.add((uri, RDFS.range, range_uri))

        elif self.leafref_resolver.is_leafref(resolved_type_stmt):
            # Defer to Pass 2 for leafrefs
            leafref_pending = [uri, resolved_type_stmt, full_path, parent_uri, prop_name]
            self.pending_leafrefs.append(leafref_pending)
            range_uri = None 

        elif is_union and self._union_identity_bases(resolved_type_stmt):
            # Union of identityrefs: the value is an identity IRI. One rdfs:range per member base
            # (_unify_shared_domains_ranges merges several into a generated superclass); SHACL gets an
            # sh:or of sh:class from _add_type_constraints.
            self.graph.add((uri, RDF.type, OWL.ObjectProperty))
            for id_stmt, base_name in self._union_identity_bases(resolved_type_stmt):
                self.identityref_resolved_count += 1
                self.graph.add((uri, RDFS.range, self._get_identity_uri(id_stmt, base_name)))
            range_uri = ('union', resolved_type_stmt)

        elif is_union:
            # Stardog lacks support for union axioms. We bypass OWL ranges 
            # and rely entirely on SHACL sh:or lists for validation.
            self.graph.add((uri, RDF.type, OWL.DatatypeProperty))
            # Members become an sh:or in the property shape (see _add_type_constraints).
            range_uri = ('union', resolved_type_stmt)

        elif hasattr(resolved_type_stmt, 'arg') and resolved_type_stmt.arg == 'instance-identifier':
            self.graph.add((uri, RDF.type, OWL.ObjectProperty))
            self.graph.add((uri, self.ex.isInstanceIdentifier, Literal(True, datatype=XSD.boolean)))
            range_uri = XSD.anyURI

        elif is_enum_typedef:
            typedef_mod = self._get_typedef_module(typedef_stmt) if typedef_stmt else target_mod
            range_uri = self.ex[f"types/{typedef_mod}/{type_name_clean}"]
            self.graph.add((uri, RDF.type, OWL.ObjectProperty))
            self.graph.add((uri, RDFS.range, range_uri))
        elif getattr(resolved_type_stmt, 'arg', None) == 'enumeration':
            # Inline enumeration: same treatment as an enumeration typedef (class + individuals,
            # ObjectProperty ranged to the class), with the class named after the leaf.
            range_uri = self._get_inline_enum_class(name, resolved_type_stmt)
            self.graph.add((uri, RDF.type, OWL.ObjectProperty))
            self.graph.add((uri, RDFS.range, range_uri))
            if parent_uri:
                self.inline_enum_props.setdefault(uri, set()).add((range_uri, self._property_shape_uri(parent_uri, prop_name)))
        else:
            # target_mod is where _leaf_type_info found the typedef: for an unprefixed type used in another
            # module's grouping (e.g. ietf-l2-topology 'type vni' expanded into ietf-l2-topology-state) the
            # module being walked would miss it and fall back to xsd:string.
            range_uri = self.type_resolver.resolve_type(type_stmt, target_mod, self._get_target_module_from_prefix)
            self.graph.add((uri, RDF.type, OWL.DatatypeProperty))
            self.graph.add((uri, RDFS.range, range_uri))

        self.graph.add((uri, RDFS.label, Literal(prop_name)))
        if parent_uri: self.graph.add((uri, RDFS.domain, parent_uri))

        # 2. Metadata Extraction
        is_mandatory = False
        is_config = True
        status_val = None
        min_elements = 0
        max_elements = 0
        
        if hasattr(stmt, 'substmts'):
            for sub in stmt.substmts:
                if hasattr(sub, 'keyword'):
                    if sub.keyword == 'description' and hasattr(sub, 'arg'):
                        self.graph.add((uri, RDFS.comment, Literal(sub.arg)))
                    elif sub.keyword == 'mandatory' and getattr(sub, 'arg', '') == 'true':
                        is_mandatory = True
                    elif sub.keyword == 'config' and getattr(sub, 'arg', '') == 'false':
                        is_config = False
                    elif sub.keyword == 'status' and hasattr(sub, 'arg'):
                        status_val = sub.arg
                    elif sub.keyword == 'min-elements':
                        try: min_elements = int(sub.arg)
                        except: pass
                    elif sub.keyword == 'max-elements':
                        try: 
                            if sub.arg != 'unbounded': max_elements = int(sub.arg)
                        except: pass

        # Cardinality (7.6.5 mandatory, 7.7.5 min-elements): unconditional on the parent, or only while the
        # enclosing case is present when the leaf is in a choice.
        need = max(1, min_elements) if (is_mandatory or min_elements > 0) else 0
        if parent_uri is not None and need:
            need = self._require_child(parent_uri, uri, need, name, stmt)
        if self.leafref_resolver.is_leafref(resolved_type_stmt) and self.pending_leafrefs \
                and self.pending_leafrefs[-1][0] == uri and len(self.pending_leafrefs[-1]) == 5:
            self.pending_leafrefs[-1].extend([None, None, bool(need), need, max_elements, is_leaf_list,
                                              self._require_instance(type_stmt)])

        # Recorded per contributing leaf; the shared property is flagged only if all are state (_apply_leaf_state).
        leaf_state = self._is_state_node(not is_config, parent_uri)
        if leaf_state is not None:
            self.leaf_state.setdefault(uri, []).append(leaf_state)

        self.leaf_deprecation.setdefault(uri, []).append(status_val in ('deprecated', 'obsolete'))

        # Units belong to the path: recorded per leaf (the shared property gets ex:unit only if all
        # contributing leaves agree, _apply_leaf_units) and put on this class's property shape below.
        units_val = self._effective_units(stmt, type_stmt)
        self.leaf_units.setdefault(uri, []).append(units_val)

        # 3. Pure SHACL Property Shape
        if parent_uri and not self.leafref_resolver.is_leafref(resolved_type_stmt):
            shape_uri = self._property_shape_uri(parent_uri, prop_name)
            self.shacl_graph.add((shape_uri, RDF.type, SH.PropertyShape))
            self.shacl_graph.add((shape_uri, SH.path, uri))
            self._annotate_if_feature(stmt, shape_uri, self.shacl_graph)
            if units_val:
                self.shacl_graph.add((shape_uri, self.ex.unit, Literal(units_val)))
            
            # SAFE Datatype, Class Range, or UNION mapped to SHACL
            if isinstance(range_uri, tuple) and range_uri[0] == 'union':
                union_mod = self._get_typedef_module(typedef_stmt if typedef_stmt is not None else range_uri[1])
                self._add_type_constraints(shape_uri, range_uri[1], union_mod)

            elif range_uri:
                if "http://www.w3.org/2001/XMLSchema#" in str(range_uri):
                    self.shacl_graph.add((shape_uri, SH.datatype, range_uri))
                elif range_uri == RDFS.Literal:
                    self.shacl_graph.add((shape_uri, SH.nodeKind, SH.Literal))
                else:
                    self.shacl_graph.add((shape_uri, SH['class'], range_uri))
                    self.shacl_graph.add((shape_uri, SH.nodeKind, SH.IRI))
            
            # Apply Cardinality
            if need:
                self.shacl_graph.add((shape_uri, SH.minCount, Literal(need)))
            if not is_leaf_list:
                self.shacl_graph.add((shape_uri, SH.maxCount, Literal(1)))
            elif max_elements > 0:
                self.shacl_graph.add((shape_uri, SH.maxCount, Literal(max_elements)))

            # default (7.6.1, 7.7.4): the node's own, else the nearest typedef's. A leaf has one
            # (sh:defaultValue, not validated); a leaf-list may have several (ex:yangDefault).
            dflts, src = stmt.search('default'), stmt
            if not dflts:
                for t in self._type_chain(type_stmt):
                    td = self._lookup_typedef(t)
                    if td is not None and td[2].search_one('default') is not None:
                        dflts, src = [td[2].search_one('default')], td[2]
                        break
            for d in dflts:
                self.shacl_graph.add((shape_uri, self.ex.yangDefault if is_leaf_list else SH.defaultValue,
                                      self._default_value(d.arg, range_uri, resolved_type_stmt, src)))
            ob = stmt.search_one('ordered-by')
            if ob is not None and ob.arg == 'user':
                self.shacl_graph.add((shape_uri, self.ex.orderedBy, Literal('user')))

            # range / length / pattern / fraction-digits / bits of the leaf's type and every typedef it
            # derives from (not for unions: member facets live in the sh:or members).
            if resolved_type_stmt and not is_union:
                self._add_facets(shape_uri, type_stmt)

            parent_node_shape = self._ensure_node_shape(parent_uri)
            self.shacl_graph.add((parent_node_shape, SH.property, shape_uri))

        self._process_xpath_constraints(stmt, uri, parent_uri,
                                        prop_shape=self._property_shape_uri(parent_uri, prop_name) if parent_uri else None)


    def _process_leaf_list(self, stmt: Any, path: str, parent_uri: Optional[URIRef] = None, parent_prov: str = "") -> None:
        self._process_leaf(stmt, path, parent_uri, parent_prov, is_leaf_list=True)

    def _augment_target_path(self, stmt: Any) -> Tuple[str, bool]:
        """(class path of the augment target, whether that class exists yet). The path is rooted at the
        module of the target's first node (e.g. /nw:networks/... -> /ietf-network/networks/...,
        /nw-s:networks/... -> /ietf-network-state/networks/...). If the exact path isn't registered, a
        registered path *in the same module tree* ending with it is accepted (augment paths can include
        choice/case nodes, which class paths leave out). Never another module's tree: matching any path that
        merely ended with the target attached config-tree augments to the -state tree."""
        raw_path = stmt.arg
        parts = [p for p in raw_path.split('/') if p]
        target_module_name = self.current_module_name
        if parts and ':' in parts[0]:
            target_module_name = self._get_target_module_from_prefix(stmt, parts[0].split(':')[0])
        clean_path = re.sub(r'/+', '/', re.sub(r'[a-zA-Z0-9_-]+:', '', raw_path))
        target_path = clean_path
        if target_module_name and not clean_path.startswith('/' + target_module_name + '/'):
            target_path = '/' + target_module_name + clean_path
        target_path = re.sub(r'/+', '/', target_path)
        if target_path in self.class_paths:
            return target_path, True
        root = '/' + target_module_name + '/'
        tail = clean_path.rstrip('/').split('/')[-1]
        cands = [r for r in self.class_paths if r.startswith(root) and r.split('/')[-1] == tail
                 and self._path_is_subsequence(clean_path, r[len(root) - 1:])]
        if len(cands) == 1:
            return cands[0], True
        return target_path, False

    @staticmethod
    def _path_is_subsequence(augment_path: str, class_path: str) -> bool:
        """Every node of the class path appears, in order, in the augment path (which may add choice/case)."""
        want = [p for p in class_path.split('/') if p]
        have = iter(p for p in augment_path.split('/') if p)
        return all(any(h == w for h in have) for w in want)

    def _process_augment(self, stmt: Any) -> None:
        if not hasattr(stmt, 'arg') or self._feature_disabled(stmt):
            return
        target_path, exists = self._augment_target_path(stmt)
        choice_target = None
        if not exists:
            hit = self._augment_choice_target(stmt)
            if hit:
                target_path, choice_target = hit
        target_uri = self.ex[target_path.lstrip('/')]
        if target_path not in self.class_paths:
            self.graph.add((target_uri, RDF.type, OWL.Class))
            self.class_paths[target_path] = target_uri
        target_uri = self.class_paths[target_path]

        # Snapshot subjects before processing so we can stamp new ones with provenance
        before_subjects = set(self.graph.subjects())
        self._augment_into(stmt, target_path, target_uri, choice_target)

        # Stamp newly-created subjects with augmenting-module provenance
        aug_module_uri = self.ex[f"module/{self.current_module_name}"]
        self.graph.add((aug_module_uri, RDF.type, OWL.Ontology))
        self.graph.add((aug_module_uri, RDFS.label, Literal(self.current_module_name)))
        for new_uri in set(self.graph.subjects()) - before_subjects:
            if isinstance(new_uri, URIRef):
                self.graph.add((new_uri, RDFS.isDefinedBy, aug_module_uri))
                self.graph.add((new_uri, PROV.wasAttributedTo, aug_module_uri))

    DATA_KEYWORDS = ('leaf', 'leaf-list', 'container', 'list', 'choice', 'uses', 'anydata', 'anyxml', 'action', 'notification')

    def _augment_into(self, stmt: Any, target_path: str, target_uri: URIRef,
                      choice_target: Optional[Tuple[Tuple[str, str], Optional[str]]] = None) -> None:
        """Add an augment's nodes to the target class (7.17). A choice target gains cases (a 'case', or a
        data node as a shorthand case); a case target gains nodes in that case."""
        parent_prov = self.prov_paths.get(target_path, "")
        before_contrib = self._contribution_snapshot(target_path, target_uri)
        has_when = stmt.search_one('when') is not None
        if has_when:
            self._when_stack.append(target_uri)
        try:
            self._augment_nodes(stmt, target_path, target_uri, choice_target, parent_prov)
        finally:
            if has_when:
                self._when_stack.pop()

        # 'when' on the augment: the augmenting nodes exist only when it holds (context = the target node)
        self._queue_contributed_when(stmt, 'augment', target_path, target_path, target_uri, before_contrib)

    def _augment_nodes(self, stmt: Any, target_path: str, target_uri: URIRef,
                       choice_target: Optional[Tuple[Tuple[str, str], Optional[str]]], parent_prov: str) -> None:
        subs = [x for x in (stmt.substmts or []) if getattr(x, 'keyword', None) in self.DATA_KEYWORDS + ('case',)]
        if choice_target is not None and choice_target[1] is None:
            for sub in subs:
                if sub.keyword == 'case':
                    self._process_case(choice_target[0], sub.arg, list(sub.substmts or []), sub, target_path, target_uri, parent_prov)
                else:
                    self._process_case(choice_target[0], sub.arg.split(':')[-1], [sub], None, target_path, target_uri, parent_prov)
        elif choice_target is not None:
            self._process_case(choice_target[0], choice_target[1], subs, None, target_path, target_uri, parent_prov)
        else:
            for sub in subs:
                keyword = sub.keyword
                child_path = f"{target_path}/{sub.arg}"
                if keyword in ('leaf', 'leaf-list'):
                    self._process_leaf(sub, child_path, target_uri, parent_prov, is_leaf_list=(keyword == 'leaf-list'))
                elif keyword == 'uses':
                    self._process_uses_in_container(sub, target_path, target_uri)
                elif keyword == 'container':
                    self._process_container(sub, child_path, target_uri, parent_prov)
                elif keyword == 'list':
                    # lists need _process_list (keys, key constraints), not container handling
                    self._process_list(sub, child_path, target_uri, parent_prov)
                elif keyword == 'choice':
                    self._process_choice(sub, target_path, target_uri, parent_prov)
                else:
                    self._process_other_child(sub, target_path, target_uri, parent_prov)

    def _process_rpc(self, stmt: Any) -> None:
        if not hasattr(stmt, 'arg'): return
        name = stmt.arg
        uri = self.ex[f"rpc/{self.current_module_name}/{name}"]
        self.graph.add((uri, RDF.type, OWL.Class))
        self.graph.add((uri, RDFS.label, Literal(name)))
        self._annotate_operation(stmt, uri)
        self.rpc_classes[name] = uri

    def _annotate_operation(self, stmt: Any, uri: URIRef) -> None:
        """Describe an rpc/notification stub class: YANG description, provenance, status, and the names of
        its top-level payload nodes (ex:yangPayload). The payload leaves are not converted into properties:
        they would join the shared ex:<leaf> properties (e.g. split ex:name into name/name-ref because of a
        leafref) and count towards config/state flags, although notification content is neither."""
        self.graph.add((uri, PROV.wasDerivedFrom, Literal(self._get_prov_segment(stmt))))
        self.graph.add((uri, RDFS.isDefinedBy, self.ex[f"module/{self.current_module_name}"]))
        desc = stmt.search_one('description')
        if desc is not None and desc.arg:
            self.graph.add((uri, RDFS.comment, Literal(desc.arg)))
        status = stmt.search_one('status')
        if status is not None and status.arg in ('deprecated', 'obsolete'):
            self.graph.add((uri, OWL.deprecated, Literal(True, datatype=XSD.boolean)))
        def payload(node: Any) -> List[str]:
            names: List[str] = []
            for sub in getattr(node, 'substmts', []) or []:
                kw = getattr(sub, 'keyword', None)
                if kw in ('leaf', 'leaf-list', 'container', 'list', 'anydata', 'anyxml'):
                    names.append(sub.arg.split(':')[-1])
                elif kw in ('choice', 'case', 'input', 'output'):
                    names.extend(payload(sub))
                elif kw == 'uses':
                    grp = getattr(sub, 'i_grouping', None) or self._resolve_uses_grouping(sub)
                    names.extend(payload(grp) if grp is not None else [sub.arg.split(':')[-1]])
            return names
        for n in dict.fromkeys(payload(stmt)):
            self.graph.add((uri, self.ex.yangPayload, Literal(n)))

    def _process_notification(self, stmt: Any) -> None:
        if not hasattr(stmt, 'arg'): return
        name = stmt.arg
        uri = self.ex[f"notification/{self.current_module_name}/{name}"]
        self.graph.add((uri, RDF.type, OWL.Class))
        self.graph.add((uri, RDFS.label, Literal(name)))
        self._annotate_operation(stmt, uri)

    def _process_uses_in_container(self, uses_stmt: Any, target_path: str, target_uri: Optional[URIRef]) -> None:
        """Expand a uses (7.13) into the target class: the class becomes rdfs:subClassOf the grouping class and
        the grouping's nodes are converted on it, after refine / deviation edits. target_uri None: a uses at
        module level, whose nodes are top-level nodes."""
        if not hasattr(uses_stmt, 'arg') or self._feature_disabled(uses_stmt): return
        grouping_name = uses_stmt.arg

        # 1. Maintain semantic link to the grouping class
        grouping_uri = self._get_grouping_uri(uses_stmt, grouping_name)
        if target_uri is not None:
            self.graph.add((target_uri, RDFS.subClassOf, grouping_uri))
        
        if not self.grouping_resolver: return
        target_mod = self._grouping_scope_module or self.current_module_name
        if ':' in grouping_name:
            prefix = grouping_name.split(':')[0]
            target_mod = self._get_target_module_from_prefix(uses_stmt, prefix)

        grouping_children = self.grouping_resolver.get_grouping_children(grouping_name, target_mod)

        if not grouping_children:
            log.warning(f" Could not resolve grouping: {grouping_name}")
            return

        # Ensure the target class has a NodeShape to hold the grouping's constraints
        if target_uri is not None:
            self._ensure_node_shape(target_uri)

        # refine (7.13.2) edits the copied nodes before they are converted, so refined mandatory /
        # min-elements / presence / must / default / config ... take effect through the normal code paths.
        edits = [([st.split(':')[-1] for st in r.arg.split('/') if st], ('refine', list(r.substmts or [])))
                 for r in uses_stmt.search('refine')]
        edits += [([st for st in e.arg.split('/') if st], e.x_edit) for e in uses_stmt.substmts
                  if getattr(e, 'keyword', None) == '_edit']
        direct = {n.split(':')[-1] for n, _, kw in grouping_children if kw != 'uses'}
        before = self._contribution_snapshot(target_path, target_uri) if target_uri is not None else None
        has_when = uses_stmt.search_one('when') is not None and target_uri is not None
        if has_when:
            self._when_stack.append(target_uri)

        # Unprefixed 'uses' inside a grouping (including inside nested containers)
        # must be LOOKED UP in the module that DEFINES the grouping. Only the lookup
        # is scoped; current_module_name (paths/attribution) is left unchanged.
        saved_scope = self._grouping_scope_module
        self._grouping_scope_module = target_mod
        try:
            for child_name, child_stmt, keyword in grouping_children:
                if keyword == 'uses':
                    pushed = [(st, ed) for st, ed in edits if st[0] not in direct]
                    if pushed:
                        child_stmt = child_stmt.copy()
                        for st, ed in pushed:
                            self._add_synthetic_edit(child_stmt, st, ed)
                    self._process_uses_in_container(child_stmt, target_path, target_uri)
                    continue

                mine = [(st[1:], ed) for st, ed in edits if st[0] == child_name.split(':')[-1]]
                if any(not st and ed[0] == 'not-supported' for st, ed in mine):
                    continue                     # deviate not-supported on the grouping's node itself
                if mine:
                    child_stmt = child_stmt.copy()
                    for st, ed in mine:
                        self._push_edit(child_stmt, st, ed)
                if self._feature_disabled(child_stmt):
                    continue                     # an if-feature added by refine is false

                child_path = f"{target_path}/{child_name}"
                parent_prov = self.prov_paths.get(target_path, "")
                if keyword in ('leaf', 'leaf-list'):
                    self._process_leaf(child_stmt, child_path, target_uri, parent_prov, is_leaf_list=(keyword == 'leaf-list'))
                elif keyword == 'container':
                    self._process_container(child_stmt, child_path, target_uri, parent_prov)
                elif keyword == 'list':
                    self._process_list(child_stmt, child_path, target_uri, parent_prov)
                elif keyword == 'choice':
                    self._process_choice(child_stmt, target_path, target_uri, parent_prov)
                elif target_uri is None:
                    self._process_top_node(child_stmt)
                else:
                    self._process_other_child(child_stmt, target_path, target_uri, parent_prov)
        finally:
            self._grouping_scope_module = saved_scope
            if has_when:
                self._when_stack.pop()

        # augment inside uses (7.17): its target is a descendant of the expanded grouping
        for aug in uses_stmt.search('augment'):
            self._augment_in_uses(aug, target_path, target_uri)

        # 'when' on the uses (7.21.5): the grouping's nodes exist only when it holds (context = the parent)
        if target_uri is not None:
            self._queue_contributed_when(uses_stmt, 'uses', target_path, target_path, target_uri, before)

        self.uses_count += 1

    REFINE_ADDS = ('must', 'if-feature')   # 7.13.2: these are added; the other refinable properties replace
    DEVIATE_MULTI = ('must', 'unique')       # 7.20.3.2: may occur several times (default too, on a leaf-list)

    def _apply_edit(self, node: Any, edit: Tuple[str, List[Any]]) -> None:
        """Apply a refine (7.13.2) or a deviate add/replace/delete (7.20.3.2) to a node (a private copy, or
        the module's own statement for a deviation)."""
        kind, subs = edit
        def multi(kw: str) -> bool:
            return kw in self.DEVIATE_MULTI or (kw == 'default' and node.keyword == 'leaf-list') or isinstance(kw, tuple)
        if kind == 'refine':
            replaced = {x.keyword for x in subs if x.keyword not in self.REFINE_ADDS and not isinstance(x.keyword, tuple)}
            node.substmts = [x for x in node.substmts if x.keyword not in replaced] + list(subs)
        elif kind in ('add', 'replace'):
            replaced = {x.keyword for x in subs if kind == 'replace' or not multi(x.keyword)}
            if kind == 'add' and 'default' in replaced and node.keyword == 'leaf-list':
                replaced.discard('default')
            node.substmts = [x for x in node.substmts if x.keyword not in replaced] + list(subs)
        elif kind == 'delete':
            gone = {(x.keyword, x.arg) for x in subs}
            node.substmts = [x for x in node.substmts if (x.keyword, x.arg) not in gone]
        else:
            raise ValueError(f"unknown schema edit {kind}")

    SCHEMA_NODE_KEYWORDS = ('leaf', 'leaf-list', 'container', 'list', 'choice', 'case', 'anydata', 'anyxml',
                            'input', 'output', 'action', 'notification', 'rpc')

    def _direct_schema_child(self, node: Any, name: str) -> Optional[Any]:
        for sub in getattr(node, 'substmts', []) or []:
            if getattr(sub, 'keyword', None) in self.SCHEMA_NODE_KEYWORDS and (sub.arg or '').split(':')[-1] == name:
                return sub
        return None

    def _push_edit(self, node: Any, steps: List[str], edit: Tuple[str, List[Any]]) -> None:
        """Apply an edit to the descendant of node named by steps (a descendant schema node identifier; node
        is a private copy). A shorthand case is the implicit case node named like its data node (choice/x/x).
        If the target comes from a nested uses, the edit is handed to that uses."""
        if not steps:
            self._apply_edit(node, edit)
            return
        step = steps[0]
        sub = self._direct_schema_child(node, step)
        if sub is not None:
            rest = steps[1:]
            if node.keyword == 'choice' and sub.keyword != 'case' and rest[:1] == [step]:
                rest = rest[1:]           # choice/x/x: the implicit case, then the node
            if not rest and edit[0] == 'not-supported':
                node.substmts = [x for x in node.substmts if x is not sub]
            else:
                self._push_edit(sub, rest, edit)
            return
        for sub in node.substmts:
            if getattr(sub, 'keyword', None) == 'uses':
                self._add_synthetic_edit(sub, steps, edit)

    def _add_synthetic_edit(self, uses_stmt: Any, steps: List[str], edit: Tuple[str, List[Any]]) -> None:
        """Hand an edit for a node of a uses' grouping to that uses (the shared grouping is not changed)."""
        e = pyang_statements.new_statement(uses_stmt.top, uses_stmt, uses_stmt.pos, '_edit', '/'.join(steps))
        e.x_edit = edit
        uses_stmt.substmts.append(e)

    # ------------------------------------------------------------------ features (7.20.1-2)
    def _module_stmt(self, name: str) -> Optional[Any]:
        for key, m in self.resolver.modules.items():
            if extract_module_name(key) == name:
                return m
        return None

    def _feature_supported(self, module: str, name: str, seen: Tuple[str, ...] = ()) -> bool:
        """A feature is supported if --features doesn't exclude it and its own if-features hold."""
        key = f"{module}:{name}"
        if key in self._feature_cache:
            return self._feature_cache[key]
        if key in seen:
            return False
        m = self._module_stmt(module)
        f = m.search_one('feature', name) if m is not None else None
        if f is None:
            ok = False
        elif self.features is not None and module in self.features and name not in self.features[module]:
            ok = False
        else:
            ok = all(self._if_feature_true(x, seen + (key,)) for x in f.search('if-feature'))
        self._feature_cache[key] = ok
        return ok

    def _if_feature_true(self, if_stmt: Any, seen: Tuple[str, ...] = ()) -> bool:
        """Evaluate an if-feature expression (7.20.2): identifiers, not, and, or, parentheses."""
        toks = re.findall(r"\(|\)|[^\s()]+", if_stmt.arg or '')
        pos = 0
        def peek():
            return toks[pos] if pos < len(toks) else None
        def take():
            nonlocal pos
            pos += 1
            return toks[pos - 1]
        def expr():
            v = term()
            while peek() == 'or':
                take(); v = term() or v
            return v
        def term():
            v = factor()
            while peek() == 'and':
                take(); v = factor() and v
            return v
        def factor():
            t = take()
            if t == 'not':
                return not factor()
            if t == '(':
                v = expr(); take()
                return v
            pfx, _, name = t.rpartition(':')
            mod = self._get_target_module_from_prefix(if_stmt, pfx) if pfx else self._get_typedef_module(if_stmt)
            return self._feature_supported(mod, name, seen)
        return bool(toks) and expr()

    def _feature_disabled(self, stmt: Any) -> bool:
        return any(not self._if_feature_true(x) for x in (stmt.search('if-feature') if hasattr(stmt, 'search') else []))

    def _apply_features(self) -> None:
        """Remove every statement whose if-feature is false (data nodes, uses, augments, identities, enums,
        bits, ...): the server does not implement it. A refine's if-feature applies to its target, so it is
        evaluated after refinement (_process_uses_in_container)."""
        removed = 0
        def walk(node: Any) -> None:
            nonlocal removed
            keep = []
            for sub in getattr(node, 'substmts', []) or []:
                if getattr(sub, 'keyword', None) not in ('refine', 'feature') and self._feature_disabled(sub):
                    removed += 1
                    continue
                keep.append(sub)
                walk(sub)
            node.substmts = keep
        for _, m in sorted(self.resolver.modules.items()):
            walk(m)
        if self.features is not None or removed:
            off = sorted(k for k, v in self._feature_cache.items() if not v)
            log.info(f"  ✓ Features not supported: {', '.join(off) or 'none'}; statements removed: {removed}")

    def _record_features(self) -> None:
        """Each feature as an individual with ex:featureSupported (and its description)."""
        for key, m in sorted(self.resolver.modules.items()):
            mod = extract_module_name(key)
            for f in m.search('feature'):
                uri = self.ex[f"feature/{mod}/{f.arg}"]
                self.graph.add((uri, RDF.type, OWL.NamedIndividual))
                self.graph.add((uri, RDFS.label, Literal(f.arg)))
                self.graph.add((uri, RDFS.isDefinedBy, self.ex[f"module/{mod}"]))
                self.graph.add((uri, self.ex.featureSupported, Literal(self._feature_supported(mod, f.arg), datatype=XSD.boolean)))
                d = f.search_one('description')
                if d is not None and d.arg:
                    self.graph.add((uri, RDFS.comment, Literal(d.arg)))

    def _annotate_if_feature(self, stmt: Any, subject: Any, graph: Optional[Graph] = None) -> None:
        """ex:ifFeature for each if-feature, and ex:yangExtension 'module:extension argument' for each
        extension statement (7.19) on the node."""
        g = graph if graph is not None else self.graph
        for x in (stmt.search('if-feature') if hasattr(stmt, 'search') else []):
            g.add((subject, self.ex.ifFeature, Literal(x.arg)))
        for x in getattr(stmt, 'substmts', []) or []:
            if isinstance(getattr(x, 'keyword', None), tuple):
                pfx, name = x.keyword
                mod = self._get_target_module_from_prefix(x, pfx)
                g.add((subject, self.ex.yangExtension, Literal(f"{mod}:{name}" + (f" {x.arg}" if x.arg else ""))))

    def _register_submodules(self) -> None:
        """Submodules belong to their module (7.2): their names map to it (extract_module_name)."""
        for key, m in self.resolver.modules.items():
            if getattr(m, 'keyword', None) == 'submodule':
                bt = m.search_one('belongs-to')
                if bt is not None:
                    SUBMODULE_PARENT[extract_module_name(key)] = bt.arg
                    SUBMODULE_PARENT[m.arg] = bt.arg

    @staticmethod
    def _latest_revision(m: Any) -> Optional[str]:
        revs = sorted((r.arg for r in m.search('revision')), reverse=True)
        return revs[0] if revs else None

    def _record_module_metadata(self) -> None:
        """Per module (ex:module/<name>): yang-version, latest revision (owl:versionInfo), namespace, prefix,
        description, imported modules and included submodules; extension definitions as individuals (7.19).
        An import's revision-date (7.1.5) that differs from the loaded revision is reported."""
        for key, m in sorted(self.resolver.modules.items()):
            mod = extract_module_name(key)
            uri = self.ex[f"module/{mod}"]
            if m.keyword == 'submodule':
                self.graph.add((uri, self.ex.includesSubmodule, Literal(m.arg)))
            else:
                yv = m.search_one('yang-version')
                self.graph.add((uri, self.ex.yangVersion, Literal(yv.arg if yv is not None else "1")))
                rev = self._latest_revision(m)
                if rev:
                    self.graph.add((uri, OWL.versionInfo, Literal(rev)))
                for kw, prop in (('namespace', self.ex.yangNamespace), ('prefix', self.ex.yangPrefix)):
                    x = m.search_one(kw)
                    if x is not None:
                        self.graph.add((uri, prop, Literal(x.arg)))
                d = m.search_one('description')
                if d is not None and d.arg:
                    self.graph.add((uri, RDFS.comment, Literal(d.arg)))
            for imp in m.search('import'):
                target = extract_module_name(imp.arg)
                self.graph.add((uri, self.ex.importsModule, self.ex[f"module/{target}"]))
                rd = imp.search_one('revision-date')
                loaded = self._module_stmt(target)
                if rd is not None and loaded is not None and self._latest_revision(loaded) not in (None, rd.arg):
                    log.warning(f"  ⚠ {mod} imports {target} revision {rd.arg}, but revision "
                                f"{self._latest_revision(loaded)} is loaded")
            for ext in m.search('extension'):
                e = self.ex[f"extension/{mod}/{ext.arg}"]
                self.graph.add((e, RDF.type, OWL.NamedIndividual))
                self.graph.add((e, RDFS.label, Literal(ext.arg)))
                self.graph.add((e, RDFS.isDefinedBy, uri))
                arg = ext.search_one('argument')
                if arg is not None:
                    self.graph.add((e, self.ex.extensionArgument, Literal(arg.arg)))
                d = ext.search_one('description')
                if d is not None and d.arg:
                    self.graph.add((e, RDFS.comment, Literal(d.arg)))
            self._annotate_if_feature(m, uri)

    # ------------------------------------------------------------------ deviations (7.20.3)
    def _apply_deviations(self) -> None:
        """Apply every loaded module's deviations to their targets before conversion: not-supported removes
        the node, add/replace/delete edit its properties (7.20.3.2). Targets inside a uses are handed to that
        uses; targets added by an augment are edited in the augment."""
        applied = 0
        for _, m in sorted(self.resolver.modules.items()):
            for dev in m.search('deviation'):
                for d in dev.search('deviate'):
                    if self._apply_deviate(dev, (d.arg, list(d.substmts or []))):
                        applied += 1
        if applied:
            log.info(f"  ✓ Deviations applied: {applied}")

    def _apply_deviate(self, dev: Any, edit: Tuple[str, List[Any]]) -> bool:
        parts = [p for p in dev.arg.split('/') if p]
        if not parts:
            return False
        pfx = parts[0].split(':')[0] if ':' in parts[0] else None
        mod = self._get_target_module_from_prefix(dev, pfx) if pfx else self._get_typedef_module(dev)
        node = self._module_stmt(mod)
        steps = [p.split(':')[-1] for p in parts]
        names: List[str] = []
        i = 0
        while node is not None and i < len(steps):
            step = steps[i]
            holder, child = node, self._direct_schema_child(node, step)
            if child is None:
                for u in (x for x in node.substmts if getattr(x, 'keyword', None) == 'uses'):
                    grp = self._grouping_of_uses(u)
                    if grp is not None and self._find_schema_child(grp, step) is not None:
                        self._add_synthetic_edit(u, steps[i:], edit)
                        return True
                for aug in self._augments_of(names):
                    holder, child = aug, self._direct_schema_child(aug, step)
                    if child is not None:
                        break
                    for u in (x for x in aug.substmts if getattr(x, 'keyword', None) == 'uses'):
                        grp = self._grouping_of_uses(u)
                        if grp is not None and self._find_schema_child(grp, step) is not None:
                            self._add_synthetic_edit(u, steps[i:], edit)
                            return True
            if child is None:
                log.warning(f"  ⚠ deviation '{dev.arg}': target '{step}' not found; not applied")
                return False
            nxt = i + 1
            if node.keyword == 'choice' and child.keyword != 'case' and steps[nxt:nxt + 1] == [step]:
                nxt += 1                          # choice/x/x: implicit case
            if nxt >= len(steps):
                if edit[0] == 'not-supported':
                    holder.substmts = [x for x in holder.substmts if x is not child]
                else:
                    self._apply_edit(child, edit)
                return True
            names.append(step)
            node, i = child, nxt
        return False

    def _grouping_of_uses(self, uses_stmt: Any) -> Optional[Any]:
        """The grouping a uses names, by YANG scoping (enclosing statements, then the module named by the
        prefix); works before the resolvers exist."""
        pfx, _, name = (uses_stmt.arg or '').rpartition(':')
        if not pfx:
            node = getattr(uses_stmt, 'parent', None)
            while node is not None:
                g = node.search_one('grouping', name) if hasattr(node, 'search_one') else None
                if g is not None:
                    return g
                node = getattr(node, 'parent', None)
            mod = self._get_typedef_module(uses_stmt)
        else:
            mod = self._get_target_module_from_prefix(uses_stmt, pfx)
        m = self._module_stmt(mod)
        return m.search_one('grouping', name) if m is not None else None

    def _augments_of(self, names: List[str]) -> List[Any]:
        """Top-level augment statements whose target (local names, choice/case included) is names."""
        out = []
        for _, m in sorted(self.resolver.modules.items()):
            for aug in m.search('augment'):
                if [p.split(':')[-1] for p in aug.arg.split('/') if p] == names:
                    out.append(aug)
        return out

    def _augment_in_uses(self, aug: Any, target_path: str, target_uri: URIRef) -> None:
        """'augment' inside 'uses': the path is relative to the uses' parent, through the expanded nodes."""
        steps = [st.split(':')[-1] for st in aug.arg.split('/') if st]
        cur_path, choice_target = target_path, None
        i = 0
        while i < len(steps):
            step = steps[i]
            if f"{cur_path}/{step}" in self.class_paths:
                cur_path = f"{cur_path}/{step}"
            elif (cur_path, step) in self.choice_registry:
                case = steps[i + 1] if i + 1 < len(steps) else None
                if i + 2 < len(steps):
                    i += 2                    # through choice/case to a node inside the case
                    continue
                choice_target = ((cur_path, step), case)
                break
            else:
                log.warning(f"  ⚠ augment '{aug.arg}' in uses at {target_path}: '{step}' not found")
                return
            i += 1
        self._augment_into(aug, cur_path, self.class_paths.get(cur_path, target_uri), choice_target)

    def _augment_choice_target(self, stmt: Any) -> Optional[Tuple[str, Tuple[Tuple[str, str], Optional[str]]]]:
        """(class path, (choice key, case or None)) when an augment targets a choice or a case of one."""
        parts = [p for p in stmt.arg.split('/') if p]
        module = self.current_module_name
        if parts and ':' in parts[0]:
            module = self._get_target_module_from_prefix(stmt, parts[0].split(':')[0])
        steps = [p.split(':')[-1] for p in parts]
        root = '/' + module
        hits = []
        for (cp, cname), e in self.choice_registry.items():
            if not (cp == root or cp.startswith(root + '/')):
                continue
            rel = cp[len(root):] or '/'
            if steps[-1] == cname and self._path_is_subsequence('/'.join(steps[:-1]), rel):
                hits.append((cp, ((cp, cname), None)))
            elif len(steps) > 1 and steps[-2] == cname and steps[-1] in e['cases'] \
                    and self._path_is_subsequence('/'.join(steps[:-2]), rel):
                hits.append((cp, ((cp, cname), steps[-1])))
        return hits[0] if len(hits) == 1 else None

    def _process_deferred_augmentations(self) -> None:
        """Process augments in dependency order: an augment runs once its target class exists, so an augment
        of a node that another augment adds (e.g. ietf-l2-topology on /nw:networks/nw:network/nt:link, which
        ietf-network-topology adds) waits for it. Augments whose target never appears run last and create it."""
        pending = list(self.deferred_augments)
        while pending:
            waiting = []
            for module_name, stmt in pending:
                self.current_module_name = module_name
                if self._augment_target_path(stmt)[1] or self._augment_choice_target(stmt):
                    self._process_augment(stmt)
                else:
                    waiting.append((module_name, stmt))
            if len(waiting) == len(pending):
                for module_name, stmt in waiting:
                    self.current_module_name = module_name
                    log.warning(f"  ⚠ augment {stmt.arg} ({module_name}): target not defined by any module; creating it")
                    self._process_augment(stmt)
                break
            pending = waiting

    def _process_containers_for_properties(self) -> None:
        """
        Pass 8: Generates OWL ObjectProperties for all container and list relationships 
        and attaches strict SHACL validation to enforce correct child targeting.
        """
        for path, uri in list(self.class_paths.items()):
            child_paths = [p for p in self.class_paths.keys() if p.startswith(path + '/') and p.count('/') == path.count('/') + 1]
            for child_path in child_paths:
                child_name = child_path.split('/')[-1]
                
                #if child_name.startswith('case-'):
                #    continue
                    
                prop_name = 'has' + ''.join(word.capitalize() for word in child_name.split('-'))
                prop_uri = self.ex[path.lstrip('/') + '/' + prop_name]
                child_uri = self.class_paths[child_path]

                parent_prov = self.prov_paths.get(path, "")
                if parent_prov:
                    prov_string = f"{parent_prov}/{prop_name}"
                    self.graph.add((prop_uri, PROV.wasDerivedFrom, Literal(prov_string)))

                self.graph.add((prop_uri, RDF.type, OWL.ObjectProperty))
                self.graph.add((prop_uri, RDFS.label, Literal(prop_name)))
                self.graph.add((prop_uri, RDFS.domain, uri))
                self.graph.add((prop_uri, RDFS.range, child_uri))
                self.graph.add((prop_uri, RDFS.comment, Literal("Containment relation")))
                
                # Add Strict SHACL Containment Property Shape
                parent_shape = self._ensure_node_shape(uri)
                ps = BNode()
                self.shacl_graph.add((parent_shape, SH.property, ps))
                self.shacl_graph.add((ps, RDF.type, SH.PropertyShape))
                self.shacl_graph.add((ps, SH.path, prop_uri))
                self.shacl_graph.add((ps, SH['class'], child_uri))
                self.shacl_graph.add((ps, SH.nodeKind, SH.IRI))

    def _process_imported_module_bases(self) -> None:
        for module_name, module in self.resolver.modules.items():
            self.current_module_name = extract_module_name(module_name)
            if not hasattr(module, 'substmts'): continue
            for stmt in module.substmts:
                if not hasattr(stmt, 'keyword'): continue
                keyword = stmt.keyword
                if keyword == 'container':
                    normalized_path = self._normalize_path(f"/{stmt.arg}")
                    if normalized_path not in self.class_paths:
                        uri = self.ex[normalized_path.lstrip('/')]
                        prov_path = self._get_prov_segment(stmt)
                        self.graph.add((uri, PROV.wasDerivedFrom, Literal(prov_path)))
                        self.graph.add((uri, RDF.type, OWL.Class))
                        self.class_paths[normalized_path] = uri
                elif keyword == 'list':
                    normalized_path = self._normalize_path(f"/{stmt.arg}")
                    if normalized_path not in self.class_paths:
                        uri = self.ex[normalized_path.lstrip('/')]
                        self.graph.add((uri, RDF.type, OWL.Class))
                        self.class_paths[normalized_path] = uri

    def _add_pattern(self, shape: Any, pattern: str) -> None:
        """sh:pattern for a YANG pattern. YANG (XSD regex) patterns must match the whole value, while
        sh:pattern (SPARQL REGEX) matches any substring, so anchor it; the non-capturing group keeps a
        top-level alternation (a|b) inside the anchors."""
        self.shacl_graph.add((shape, SH.pattern, Literal(f"^(?:{pattern})$")))

    def _add_rdf_list(self, subject: Any, predicate: URIRef, items: List[Any]) -> None:
        """Attach items to subject as an RDF list in the SHACL graph (for sh:or / sh:in)."""
        if not items:
            return
        head = BNode()
        self.shacl_graph.add((subject, predicate, head))
        node = head
        for i, item in enumerate(items):
            self.shacl_graph.add((node, RDF.first, item))
            nxt = BNode() if i < len(items) - 1 else RDF.nil
            self.shacl_graph.add((node, RDF.rest, nxt))
            node = nxt

    def _lookup_typedef(self, type_stmt: Any) -> Optional[Tuple[str, str, Any]]:
        """(module, name, typedef stmt) for a type statement that names a top-level typedef, else None."""
        arg = getattr(type_stmt, 'arg', '') or ''
        name = arg.split(':')[-1]
        if ':' in arg:
            mod = self._get_target_module_from_prefix(type_stmt, arg.split(':')[0])
        else:
            mod = self._get_typedef_module(type_stmt)
        td = self.type_resolver.typedefs.get(f"{mod}:{name}")
        return (mod, name, td) if td is not None else None

    YANG_BUILTINS = {'binary', 'bits', 'boolean', 'decimal64', 'empty', 'enumeration', 'identityref',
                     'instance-identifier', 'int8', 'int16', 'int32', 'int64', 'leafref', 'string', 'union',
                     'uint8', 'uint16', 'uint32', 'uint64'}

    def _type_chain(self, type_stmt: Any) -> List[Any]:
        """The type statements from a use down to its built-in type, following typedefs (7.3.4)."""
        chain, t = [], type_stmt
        while t is not None and len(chain) < 32:
            chain.append(t)
            if getattr(t, 'arg', None) in self.YANG_BUILTINS:
                break
            td = self._lookup_typedef(t)
            t = td[2].search_one('type') if td else None
        return chain

    def _emit_intervals(self, shape: Any, ivs: List[Tuple[Any, Any]], natural, lo_p: URIRef, hi_p: URIRef) -> None:
        """One interval -> lo_p/hi_p on the shape; several -> sh:or of one member per interval. Bounds equal
        to the type's own limits are implied by the datatype and omitted."""
        def put(target: Any, lo: Any, hi: Any) -> None:
            if natural is None or lo != natural[0]:
                self.shacl_graph.add((target, lo_p, Literal(lo)))
            if natural is None or hi != natural[1]:
                self.shacl_graph.add((target, hi_p, Literal(hi)))
        if len(ivs) == 1:
            put(shape, *ivs[0])
            return
        members = []
        for lo, hi in ivs:
            m = BNode()
            put(m, lo, hi)
            members.append(m)
        self._add_rdf_list(shape, SH['or'], members)

    def _add_facets(self, shape: Any, type_stmt: Any, own_only: bool = False) -> None:
        """SHACL for the restrictions of a type: range (9.2.4), length (9.4.4; octets for binary, 9.8.1),
        pattern incl. invert-match (9.4.5-6), decimal64 fraction-digits (9.3.4) and bits names (9.7).
        A value must satisfy every level of the typedef chain; own_only restricts to the statement itself
        (used where the typedef's own NodeShape is already referenced through sh:node)."""
        chain = self._type_chain(type_stmt)
        builtin = getattr(chain[-1], 'arg', None) if chain else None
        if builtin not in self.YANG_BUILTINS:
            builtin = None
        levels = chain[:1] if own_only else chain
        full = not own_only or len(chain) == 1     # the statement is (or reaches) the built-in itself
        fd = None
        for t in chain:
            f = t.search_one('fraction-digits')
            if f is not None:
                fd = int(f.arg)
        bounds = YangFacets.value_bounds(builtin, fd) if builtin else None
        where = f"{getattr(type_stmt, 'arg', '?')} in {self._get_typedef_module(type_stmt)}"

        def effective(keyword: str, natural, decimal: bool):
            ivs = None
            for t in levels:
                r = t.search_one(keyword)
                if r is None:
                    continue
                try:
                    level = YangFacets.parse_intervals(r.arg, natural, decimal)
                except (ValueError, ArithmeticError) as e:
                    log.warning(f"  ⚠ {keyword} '{r.arg}' of type {where} not enforced: {e}")
                    continue
                ivs = level if ivs is None else YangFacets.intersect(ivs, level)
            return ivs

        # range
        rng = effective('range', bounds, builtin == 'decimal64')
        if builtin == 'decimal64' and bounds and full:
            rng = YangFacets.intersect(rng or [bounds], [bounds])
            self._emit_intervals(shape, rng, None, SH.minInclusive, SH.maxInclusive)
        elif rng:
            # explicit range bounds are always written: not every SHACL engine checks XSD value ranges
            self._emit_intervals(shape, rng, None, SH.minInclusive, SH.maxInclusive)

        # length (characters for string, octets for binary)
        lng = effective('length', YangFacets.LENGTH_BOUNDS, False)
        if lng:
            if builtin == 'binary':
                self._add_pattern(shape, YangFacets.binary_length_pattern(lng))
            else:
                self._emit_intervals(shape, lng, YangFacets.LENGTH_BOUNDS, SH.minLength, SH.maxLength)

        # pattern(s): all must match; an invert-match pattern must not match
        for t in levels:
            for pat in t.search('pattern'):
                mod = pat.search_one('modifier')
                if mod is not None and mod.arg == 'invert-match':
                    neg = BNode()
                    self._add_pattern(neg, pat.arg)
                    self.shacl_graph.add((shape, SH['not'], neg))
                else:
                    self._add_pattern(shape, pat.arg)

        # decimal64: at most fraction-digits significant fraction digits
        if builtin == 'decimal64' and fd and full:
            self._add_pattern(shape, YangFacets.fraction_digits_pattern(fd))

        # error-message / error-app-tag of range, length, pattern (7.5.4): recorded on the shape
        for t in levels:
            for r in [x for kw in ('range', 'length', 'pattern') for x in t.search(kw)]:
                for kw, prop in (('error-message', self.ex.errorMessage), ('error-app-tag', self.ex.errorAppTag)):
                    x = r.search_one(kw)
                    if x is not None:
                        self.shacl_graph.add((shape, prop, Literal(f"{r.keyword} {r.arg}: {x.arg}")))

        # bits: a set of the bit names of the most derived level that lists them (9.7.5)
        if builtin == 'bits':
            positions = self._bit_positions(chain)
            for t in levels:
                names = [b.arg for b in t.search('bit')]
                if names:
                    for n in names:
                        self.shacl_graph.add((shape, self.ex.bitPosition, Literal(f"{n} {positions.get(n)}")))
                    self._add_pattern(shape, YangFacets.bits_pattern(names))
                    neg = BNode()
                    self._add_pattern(neg, YangFacets.bits_duplicate_pattern())
                    self.shacl_graph.add((shape, SH['not'], neg))
                    break

    @staticmethod
    def _bit_positions(chain: List[Any]) -> Dict[str, int]:
        """Bit name -> position (9.7.4.2), from the base bits definition (a YANG 1.1 restriction keeps them):
        an explicit 'position', else one more than the highest so far (0 for the first)."""
        base = next((t for t in reversed(chain) if t.search('bit')), None)
        out: Dict[str, int] = {}
        highest = None
        for b in (base.search('bit') if base is not None else []):
            pos = b.search_one('position')
            val = int(pos.arg) if pos is not None else (0 if highest is None else highest + 1)
            out[b.arg] = val
            highest = val if highest is None else max(highest, val)
        return out

    def _add_scalar_facets(self, shape: Any, type_stmt: Any) -> None:
        """Restrictions given directly on a (non-union) type statement."""
        self._add_facets(shape, type_stmt, own_only=True)

    def _add_type_constraints(self, shape: Any, type_stmt: Any, module: str, in_union: bool = False) -> None:
        """SHACL constraints for a YANG type statement, added to shape (a NodeShape, PropertyShape or
        sh:or member). union -> sh:or of one member shape per member type (a value need only match one);
        enumeration inside a union -> sh:in of the value strings; identityref -> sh:class of the base
        identity; typedef -> sh:node to the typedef's NodeShape; built-in -> sh:datatype + facets."""
        arg = getattr(type_stmt, 'arg', None)
        if arg == 'union':
            members = []
            for m in type_stmt.search('type'):
                b = BNode()
                self._add_type_constraints(b, m, module, in_union=True)
                members.append(b)
            self._add_rdf_list(shape, SH['or'], members)
            return
        if arg == 'enumeration':
            self._add_rdf_list(shape, SH['in'], [Literal(e.arg) for e in type_stmt.search('enum')])
            return
        if arg == 'identityref':
            base = type_stmt.search_one('base')
            if base is not None:
                self.shacl_graph.add((shape, SH['class'], self._get_identity_uri(type_stmt, base.arg)))
                self.shacl_graph.add((shape, SH.nodeKind, SH.IRI))
            return
        td = self._lookup_typedef(type_stmt)
        if td:
            tmod, tname, tstmt = td
            tbase = tstmt.search_one('type')
            if in_union and tbase is not None and tbase.arg == 'enumeration':
                # Inside a union the value is a plain literal, not the enum individual.
                self._add_rdf_list(shape, SH['in'], [Literal(e.arg) for e in tbase.search('enum')])
            else:
                self.shacl_graph.add((shape, SH.node, self.ex[f"typedef/{tmod}/{tname}"]))
            self._add_scalar_facets(shape, type_stmt)  # restrictions on the use itself
            return
        dt = self.type_resolver.resolve_type(type_stmt, module, self._get_target_module_from_prefix)
        if "http://www.w3.org/2001/XMLSchema#" in str(dt):
            self.shacl_graph.add((shape, SH.datatype, dt))
        else:
            self.shacl_graph.add((shape, SH.nodeKind, SH.Literal))
        self._add_scalar_facets(shape, type_stmt)

    def _create_shacl_typedef_shapes(self) -> None:
        for module_name, module in self.resolver.modules.items():
            self.current_module_name = extract_module_name(module_name)
            if not hasattr(module, 'substmts'): continue
            for stmt in module.substmts:
                if not hasattr(stmt, 'keyword'): continue
                if stmt.keyword == 'typedef' and hasattr(stmt, 'arg'):
                    typedef_name = stmt.arg
                    is_enum = False
                    if hasattr(stmt, 'substmts'):
                        for sub in stmt.substmts:
                            if sub.keyword == 'type' and self._is_enumeration_type(sub):
                                is_enum = True

                    shape_uri = self.ex[f"typedef/{self.current_module_name}/{typedef_name}"]
                    base_stmt = stmt.search_one('type')
                    base_arg = getattr(base_stmt, 'arg', None)
                    if is_enum or base_arg in ('union', 'identityref'):
                        self.shacl_graph.add((shape_uri, RDF.type, SH.NodeShape))
                        self.shacl_graph.add((shape_uri, RDFS.label, Literal(typedef_name)))
                        if is_enum:
                            # Enum typedef leaves are ObjectProperties onto the enum individuals.
                            enum_cls = self.ex[f"types/{self.current_module_name}/{typedef_name}"]
                            self.shacl_graph.add((shape_uri, SH['class'], enum_cls))
                            self.shacl_graph.add((shape_uri, SH.nodeKind, SH.IRI))
                            self._add_rdf_list(shape_uri, SH['in'],
                                               [self.ex[f"types/{self.current_module_name}/{typedef_name}/{e.arg}"]
                                                for e in base_stmt.search('enum')])
                        else:
                            self._add_type_constraints(shape_uri, base_stmt, self.current_module_name)
                        self.typedef_restrictions[typedef_name] = shape_uri
                        continue

                    self.shacl_graph.add((shape_uri, RDF.type, SH.NodeShape))
                    self.shacl_graph.add((shape_uri, RDFS.label, Literal(typedef_name)))

                    base_type = XSD.string
                    if hasattr(stmt, 'substmts'):
                        for sub in stmt.substmts:
                            if sub.keyword == 'type':
                                base_type = self.type_resolver.resolve_type(sub, self.current_module_name, self._get_target_module_from_prefix)
                    
                    # SAFE SHACL DATATYPE BINDING
                    if "http://www.w3.org/2001/XMLSchema#" in str(base_type):
                        self.shacl_graph.add((shape_uri, SH.datatype, base_type))
                    elif base_type == RDFS.Literal:
                        self.shacl_graph.add((shape_uri, SH.nodeKind, SH.Literal))
                    else:
                        self.shacl_graph.add((shape_uri, SH['class'], base_type))
                        self.shacl_graph.add((shape_uri, SH.nodeKind, SH.IRI))

                    self._add_facets(shape_uri, base_stmt)
                    self.typedef_restrictions[typedef_name] = shape_uri

    def _process_enumerations(self) -> None:
        for module_name, module in self.resolver.modules.items():
            self.current_module_name = extract_module_name(module_name)
            if not hasattr(module, 'substmts'): continue
            for stmt in module.substmts:
                if not hasattr(stmt, 'keyword'): continue
                if stmt.keyword == 'typedef' and hasattr(stmt, 'arg'):
                    typedef_name = stmt.arg
                    if hasattr(stmt, 'substmts'):
                        for sub in stmt.substmts:
                            if hasattr(sub, 'keyword') and sub.keyword == 'type':
                                if self._is_enumeration_type(sub):
                                    self._create_enumeration_class(typedef_name, sub, self.current_module_name)
                                break

    def _enum_values(self, type_stmt: Any) -> Dict[str, int]:
        """Enum name -> value (RFC 7950 9.6.4.2): an explicit 'value', else one more than the highest value
        so far (0 for the first). A restricted enumeration (YANG 1.1) keeps its base type's values."""
        base_values: Dict[str, int] = {}
        td = self._lookup_typedef(type_stmt) if getattr(type_stmt, 'arg', None) != 'enumeration' else None
        if td is not None and td[2].search_one('type') is not None:
            base_values = self._enum_values(td[2].search_one('type'))
        out: Dict[str, int] = {}
        highest = None
        for e in type_stmt.search('enum'):
            v = e.search_one('value')
            if v is not None:
                val = int(v.arg)
            elif e.arg in base_values:
                val = base_values[e.arg]
            else:
                val = 0 if highest is None else highest + 1
            out[e.arg] = val
            highest = val if highest is None else max(highest, val)
        return out

    def _create_enumeration_class(self, enum_type_name: str, type_stmt: Any, module_name: str) -> int:
        enum_count = 0
        enum_type_uri = self.ex[f"types/{module_name}/{enum_type_name}"]
        self.graph.add((enum_type_uri, RDF.type, OWL.Class))
        self.graph.add((enum_type_uri, RDFS.label, Literal(enum_type_name)))

        if hasattr(type_stmt, 'substmts'):
            values = self._enum_values(type_stmt)
            for enum_sub in type_stmt.substmts:
                if hasattr(enum_sub, 'keyword') and enum_sub.keyword == 'enum':
                    enum_val = enum_sub.arg if hasattr(enum_sub, 'arg') else ''
                    if enum_val:
                        individual_uri = self.ex[f"types/{module_name}/{enum_type_name}/{enum_val}"]
                        self.graph.add((individual_uri, RDF.type, OWL.NamedIndividual))
                        self.graph.add((individual_uri, RDF.type, enum_type_uri))
                        self.graph.add((individual_uri, RDFS.label, Literal(enum_val)))
                        self.graph.add((individual_uri, self.ex.enumValue, Literal(values[enum_val], datatype=XSD.integer)))
                        enum_count += 1
                        if hasattr(enum_sub, 'substmts'):
                            for enum_detail in enum_sub.substmts:
                                if hasattr(enum_detail, 'keyword') and enum_detail.keyword == 'description':
                                    if hasattr(enum_detail, 'arg'):
                                        self.graph.add((individual_uri, RDFS.comment, Literal(enum_detail.arg)))
        self.enumeration_count += enum_count
        return enum_count

    def _resolve_pending_leafrefs(self) -> None:
        for item in self.pending_leafrefs:
            if len(item) == 5:
                uri, leafref_type, context_path, parent_uri, name = item
                desc, full_prov, is_mand, mine, maxe, is_leaf_list, require = None, None, False, 0, 0, False, True
            else:
                uri, leafref_type, context_path, parent_uri, name, desc, full_prov, is_mand, mine, maxe, is_leaf_list, require = item
            
            self.graph.add((uri, RDF.type, OWL.ObjectProperty))
            self.graph.add((uri, RDFS.label, Literal(name)))
            
            if desc: self.graph.add((uri, RDFS.comment, Literal(desc)))
            if full_prov: self.graph.add((uri, PROV.wasDerivedFrom, Literal(full_prov)))
            if parent_uri: self.graph.add((uri, RDFS.domain, parent_uri))
            
            resolution_result = self.leafref_resolver.resolve_leafref_target(leafref_type, context_path)
            if resolution_result:
                matched_path, target_class_uri, xpath_path = resolution_result
                
                self.graph.add((uri, self.ex.xpathPath, Literal(xpath_path)))
                
                if target_class_uri: 
                    self.graph.add((uri, RDFS.range, target_class_uri))
                    
                    if parent_uri:
                        min_c = max(1, mine) if (is_mand or mine > 0) else None
                        max_c = 1 if not is_leaf_list else (maxe if maxe > 0 else None)
                        
                        # require-instance false (9.9.3): the referenced node need not exist, so no sh:class
                        self._add_property_shape(
                            parent_uri,
                            uri,
                            value_class=target_class_uri if require else None,
                            min_count=min_c,
                            max_count=max_c,
                            message=(f"Leafref {name} must target an instance of {target_class_uri.split('/')[-1]}"
                                     if require else f"Leafref {name} (require-instance false)")
                        )
                    
                self.leafref_resolved_count += 1
            else:
                self.leafref_unresolved_count += 1
    
    def _bind_ontology_prefixes(self) -> None:
        """Bind a curated, human-readable set of prefixes derived from the
        logical structure of the ontology URI space. Groups related sub-paths
        under a single short prefix rather than auto-deriving one per unique
        namespace path."""
        base = self.base_uri.rstrip('/')

        # Curated prefix map: prefix -> namespace URI
        # Ordered from most-specific to least-specific so rdflib picks the
        # longest matching namespace when serialising.
        curated = [
            # ── Generated superclasses of shared leaf properties (_unify_shared_domains_ranges)
            ("sharedDomain", f"{base}/shared-domain/"),
            ("sharedRange",  f"{base}/shared-range/"),

            # ── IETF/L2VPN Deep Path Mappings (QoS & Signaling)
            ("l2nmTpQosPol", f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/qos/qos-classification-policy/"),
            ("l2svcSiteQos", f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/"),
            ("l2svcTpQos1",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-classification-policy/"),
            ("l2nmNdSig",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/signaling-option/"),
            ("l2nmNdLdp",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/signaling-option/ldp-or-l2tp/"),
            
            # ── Inventory & Passive Device Mappings
            ("nwiLocs",      f"{base}/ietf-network-inventory/network-inventory/locations/"),
            ("nwiRacks1",    f"{base}/ietf-network-inventory/network-inventory/racks/"),
            ("l2svcTpConn",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/"),
            # ── L2SVC Connection / L2CP Deep Paths (RFC 8466)
            ("l2svcTagged",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/tagged-interface/"),
            ("l2svcVxlan",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/tagged-interface/vxlan/"),

            # ── L2NM & L2SVC QoS / BUM Deep Paths
            ("l2nmQosPol",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/qos/qos-classification-policy/"),
            ("l2svcQosPol",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-classification-policy/"),
            ("l2svcTpQosPol",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-classification-policy/"),

            # ── Inventory Deep Paths
            ("nwiRacks",     f"{base}/ietf-network-inventory/network-inventory/racks/"),
            ("pae",          f"{base}/ietf-nwi-passive-inventory/energy-objects/power-entries/"),
            ("paeRoot",      f"{base}/ietf-nwi-passive-inventory/"),

            # ── L2SVC Site/Service Deep Mappings (RFC 8466)
            ("l2svcSite",    f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/"),
            ("l2svcQos",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-profile/"),
            ("l2svcTpQos",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-profile/"),

            # ── Connection & LAG Deep Paths
            ("l2svcBum",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/broadcast-unknown-unicast-multicast/"),
            ("l2svcTpBum",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/broadcast-unknown-unicast-multicast/"),

            # ── Ethernet Segment (ES) Deep Paths
            ("l2esSeg",      f"{base}/ietf-ethernet-segment/ethernet-segments/"),
            ("l2esSegItem",  f"{base}/ietf-ethernet-segment/ethernet-segments/ethernet-segment/"),
            ("l2esAuto",     f"{base}/ietf-ethernet-segment/ethernet-segments/ethernet-segment/esi-auto/"),
            ("l2esDf",       f"{base}/ietf-ethernet-segment/ethernet-segments/ethernet-segment/df-election/"),

            # ── L2NM Deep Path Mappings (RFC 9291)
            ("l2nmCePeBw",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/svc-ce-to-pe-bandwidth/ce-to-pe-bandwidth/"),
            ("l2nmPeCeBw",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/svc-pe-to-ce-bandwidth/pe-to-ce-bandwidth/"),
            ("l2nmCeBwCos",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/svc-ce-to-pe-bandwidth/ce-to-pe-bandwidth/cos/"),
            ("l2nmPeBwCos",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/svc-pe-to-ce-bandwidth/pe-to-ce-bandwidth/cos/"),
            ("l2nmSvcCeBw",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/svc-ce-to-pe-bandwidth/"),
            ("l2nmSvcPeBw",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/svc-pe-to-ce-bandwidth/"),

            # ── L2SVC/OAM Deep Path Mappings (RFC 8466)
            ("l2svcSvcBw",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/svc-bandwidth/"),
            ("l2nmOam1",     f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/ethernet-service-oam/cfm-802.1-ag/"),
            ("l2svcTpOam",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/oam/cfm-8021-ag/"),

            # ── Cable sub-containers
            ("cabOptical",   f"{base}/ietf-network-inventory/network-inventory/cable/optical-cable/"),
            ("cabAEnd",      f"{base}/ietf-network-inventory/network-inventory/cable/a-end/"),
            ("cabZEnd",      f"{base}/ietf-network-inventory/network-inventory/cable/z-end/"),
            ("cabChAEnd",    f"{base}/ietf-network-inventory/network-inventory/cable/child-cable/a-end/"),
            ("cabChZEnd",    f"{base}/ietf-network-inventory/network-inventory/cable/child-cable/z-end/"),

            # ── NWI sub-containers
            ("nwiNEs",       f"{base}/ietf-network-inventory/network-inventory/network-elements/"),
            ("nwiCompSwRev", f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/components/component/software-rev/"),
            ("nwiCompPatch", f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/components/component/software-rev/patch/"),
            ("nwiSwRevPatch",f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/software-rev/patch/"),
            ("nwiChassis",   f"{base}/ietf-network-inventory/network-inventory/locations/racks/rack/contained-chassis/"),
            ("nwiRefFrame",  f"{base}/ietf-network-inventory/network-inventory/locations/location/geo-location/reference-frame/"),

            # ── Network sub-containers
            ("netNetworks",  f"{base}/ietf-network/networks/"),
            ("netSuppNet",   f"{base}/ietf-network/networks/network/supporting-network/"),
            ("netSuppNode",  f"{base}/ietf-network/networks/network/node/supporting-node/"),
            ("netSuppLink",  f"{base}/ietf-network/networks/network/link/supporting-link/"),
            ("netSuppTP",    f"{base}/ietf-network/networks/network/node/termination-point/supporting-termination-point/"),
            ("netBrkChan",   f"{base}/ietf-network/networks/network/node/termination-point/inventory-mapping-attributes/port-breakout/breakout-channel/"),
            ("netPortBrk",   f"{base}/ietf-network/networks/network/node/termination-point/inventory-mapping-attributes/port-breakout/"),

            # ── Hardware sub-containers
            ("hwSensorData", f"{base}/ietf-hardware/hardware/component/sensor-data/"),
            ("hwState",      f"{base}/ietf-hardware/hardware/component/state/"),

            # ── Power sub-containers
            ("paePwrEntry",  f"{base}/ietf-power-and-energy/energy-objects/power-entry/"),
            ("paeEnergy",    f"{base}/ietf-power-and-energy/energy-objects/"),

            # ── Typedef/enumeration sub-namespaces
            ("hwAdminSt",    f"{base}/types/ietf-hardware/admin-state/"),
            ("hwOperSt",     f"{base}/types/ietf-hardware/oper-state/"),
            ("hwStandbySt",  f"{base}/types/ietf-hardware/standby-state/"),
            ("hwUsageSt",    f"{base}/types/ietf-hardware/usage-state/"),
            ("hwSensorSt",   f"{base}/types/ietf-hardware/sensor-status/"),
            ("hwSensorVSc",  f"{base}/types/ietf-hardware/sensor-value-scale/"),
            ("hwSensorVTy",  f"{base}/types/ietf-hardware/sensor-value-type/"),
            ("inetIpVer",    f"{base}/types/ietf-inet-types/ip-version/"),

            # ── SHACL / Typedef shapes
            ("shapes",       f"{base}/shapes/"),
            ("typedef",      f"{base}/typedef/"),

            # ── Top-level module roots
            ("hwRoot",       f"{base}/ietf-hardware/"),
            ("nwiRoot",      f"{base}/ietf-network-inventory/"),
            ("paeERoot",     f"{base}/ietf-power-and-energy/"),
            ("ianaHwRoot",   f"{base}/iana-hardware/"),
            ("nwiPassRoot",  f"{base}/ietf-nwi-passive-inventory/"),
            ("niLocRoot",    f"{base}/ietf-ni-location/"),

            # ── NI-Location augmentation paths (ietf-ni-location augments ietf-network-inventory)
            ("niLocLocs",    f"{base}/ietf-network-inventory/network-inventory/locations/"),
            ("niLocLoc",     f"{base}/ietf-network-inventory/network-inventory/locations/location/"),
            ("niLocPhys",    f"{base}/ietf-network-inventory/network-inventory/locations/location/physical-address/"),
            ("niLocRacks",   f"{base}/ietf-network-inventory/network-inventory/locations/racks/"),
            ("niLocRack",    f"{base}/ietf-network-inventory/network-inventory/locations/racks/rack/"),
            ("niLocRackL",   f"{base}/ietf-network-inventory/network-inventory/locations/racks/rack/rack-location/"),
            ("niLocRackC",   f"{base}/ietf-network-inventory/network-inventory/locations/racks/rack/contained-chassis/"),
            ("niLocNELoc",   f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/locations/"),
            ("niLocNELocL",  f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/locations/location/"),

            # ── Identity hierarchies
            ("idRoot",       f"{base}/identity/"),
            ("hwNotif",      f"{base}/notification/ietf-hardware/"),
            ("ianaHw",       f"{base}/identity/iana-hardware/"),
            ("nwiPassId",    f"{base}/identity/ietf-nwi-passive-inventory/"),
            ("nwiInvId",     f"{base}/identity/ietf-network-inventory/"),
            ("hwId",         f"{base}/identity/ietf-hardware/"),
            ("paeId",        f"{base}/identity/ietf-power-and-energy/"),
            ("yangId",       f"{base}/identity/ietf-yang-types/"),

            # ── Typedef / enumeration types
            ("hwTypes",      f"{base}/types/ietf-hardware/"),
            ("inetTypes",    f"{base}/types/ietf-inet-types/"),
            ("l2tTypes",     f"{base}/types/ietf-l2-topology/"),
            ("l2svcTypes",   f"{base}/types/ietf-l2vpn-svc/"),
            ("vpnRole",      f"{base}/types/ietf-vpn-common/vpn-topology-role/"),
            ("vpnTopType",   f"{base}/types/ietf-vpn-common/vpn-service-topology/"),
            ("l2tEvent",     f"{base}/types/ietf-l2-topology/l2-network-event-type/"),
            ("l2tDuplex",    f"{base}/types/ietf-l2-topology/duplex-mode/"),

            # ── Grouping abstract classes
            ("grpGeo",       f"{base}/grouping/ietf-geo-location/"),
            ("grpNwi",       f"{base}/grouping/ietf-network-inventory/"),
            ("grpNwiTop",    f"{base}/grouping/ietf-network-inventory-topology/"),
            ("grpNwiPass",   f"{base}/grouping/ietf-nwi-passive-inventory/"),
            ("grpNet",       f"{base}/grouping/ietf-network/"),
            ("grpNetTop",    f"{base}/grouping/ietf-network-topology/"),
            ("grpNiLoc",     f"{base}/grouping/ietf-ni-location/"),
            ("grpL2t",       f"{base}/grouping/ietf-l2-topology/"),
            ("grpL2t-s",     f"{base}/grouping/ietf-l2-topology-state/"),

            # ── Hardware
            ("hw",           f"{base}/ietf-hardware/hardware/"),
            ("hwComp",       f"{base}/ietf-hardware/hardware/component/"),

            # ── Network Inventory
            ("nwi",          f"{base}/ietf-network-inventory/network-inventory/"),
            ("nwiNE",        f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/"),
            ("nwiComps",     f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/components/"),
            ("nwiComp",      f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/components/component/"),
            ("nwiSwRev",     f"{base}/ietf-network-inventory/network-inventory/network-elements/network-element/software-rev/"),
            ("nwiLoc",       f"{base}/ietf-network-inventory/network-inventory/locations/location/"),
            ("nwiGeo",       f"{base}/ietf-network-inventory/network-inventory/locations/location/geo-location/"),
            ("nwiRack",      f"{base}/ietf-network-inventory/network-inventory/locations/racks/rack/"),
            ("cab",          f"{base}/ietf-network-inventory/network-inventory/cable/"),
            ("cabChild",     f"{base}/ietf-network-inventory/network-inventory/cable/child-cable/"),
            ("pdev",         f"{base}/ietf-network-inventory/network-inventory/passive-device/"),
            ("pdevPort",     f"{base}/ietf-network-inventory/network-inventory/passive-device/passive-port/"),
            ("nwiPass",      f"{base}/ietf-nwi-passive-inventory/"),

            # ── Network topology
            ("net",          f"{base}/ietf-network/networks/network/"),
            ("netLink",      f"{base}/ietf-network/networks/network/link/"),
            ("netInvMap",    f"{base}/ietf-network/networks/network/node/termination-point/inventory-mapping-attributes/"),
            ("nw-types",     f"{base}/ietf-network/networks/network/network-types/"),

            # ── Layer 2 Topology (RFC 8944)
            ("l2t",          f"{base}/ietf-l2-topology/"),
            ("l2t-s",        f"{base}/ietf-l2-topology-state/"),
            ("l2tTp",        f"{base}/ietf-l2-topology/l2-termination-point-attributes/"),
            ("l2tLink",      f"{base}/ietf-l2-topology/l2-link-attributes/"),
            ("l2tNode",      f"{base}/ietf-l2-topology/l2-node-attributes/"),

            # ── Deep Augmentation Targets (RFC 8345 base paths)
            ("nw-tp",        f"{base}/ietf-network/networks/network/node/termination-point/"),
            ("nw-s-tp",      f"{base}/ietf-network-state/networks/network/node/termination-point/"),
            ("nw-node",      f"{base}/ietf-network/networks/network/node/"),
            ("nw-s-node",    f"{base}/ietf-network-state/networks/network/node/"),
            ("nw-link",      f"{base}/ietf-network-topology/networks/network/link/"),
            ("nw-s-link",    f"{base}/ietf-network-topology-state/networks/network/link/"),
            ("nw-net",       f"{base}/ietf-network/networks/network/"),
            ("nws-net",      f"{base}/ietf-network-state/networks/network/"),
            ("nws-link",     f"{base}/ietf-network-state/networks/network/link/"),

            # ── Cross-Module Augmentations: L2 Topology Attributes
            ("l2t-s-attr",   f"{base}/ietf-l2-topology-state/ietf-network-state/networks/network/node/termination-point/l2-termination-point-attributes/"),
            ("l2t-attr",     f"{base}/ietf-l2-topology/ietf-network-state/networks/network/node/termination-point/l2-termination-point-attributes/"),
            ("nwit-s-inv",   f"{base}/ietf-network-inventory-topology/ietf-network-state/networks/network/node/termination-point/inventory-mapping-attributes/"),

            # ── Deep Augmentations: Inventory Port Breakouts
            ("nwit-bo",      f"{base}/ietf-network-inventory-topology/ietf-network/networks/network/node/termination-point/inventory-mapping-attributes/port-breakout/"),
            ("nwit-chan",     f"{base}/ietf-network-inventory-topology/ietf-network/networks/network/node/termination-point/inventory-mapping-attributes/port-breakout/breakout-channel/"),
            ("nwit-s-bo",    f"{base}/ietf-network-inventory-topology/ietf-network-state/networks/network/node/termination-point/inventory-mapping-attributes/port-breakout/"),
            ("nwit-s-chan",  f"{base}/ietf-network-inventory-topology/ietf-network-state/networks/network/node/termination-point/inventory-mapping-attributes/port-breakout/breakout-channel/"),

            # ── YANG Identity / Base Type Namespaces
            ("l2tId",        f"{base}/identity/ietf-l2-topology/"),
            ("l2tSId",       f"{base}/identity/ietf-l2-topology-state/"),
            ("ianaIfId",     f"{base}/identity/iana-if-type/"),

            # ── Layer 2 Notifications / Events
            ("l2tNotif",     f"{base}/notification/ietf-l2-topology/"),
            ("l2tSNotif",    f"{base}/notification/ietf-l2-topology-state/"),

            # ── RFC8345 base topology
            ("nt-tp",        f"{base}/ietf-network-topology/networks/network/node/termination-point/"),

            # ── VPN Common Types & Identities
            ("vpnCom",       f"{base}/ietf-vpn-common/"),

            # ── L2VPN Network Model / L2NM (RFC 9291)
            ("l2nm",         f"{base}/ietf-l2vpn-ntw/"),
            ("l2nmVpns",     f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/"),
            ("l2nmVpn",      f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/"),
            ("l2nmNodes",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/"),
            ("l2nmNode",     f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/"),
            ("l2nmTps",      f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/"),
            ("l2nmTp",       f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/"),
            ("l2nmTpConn",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/connection/"),
            ("l2nmTpLag",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/connection/lag-interface/"),
            ("l2nmTpLacp",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/connection/lag-interface/lacp/"),
            ("l2nmConnEncap",f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/connection/encapsulation/"),
            ("l2nmTpSvc",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/"),
            ("l2nmTpQos",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/qos/"),
            ("l2nmTpQosRule",f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/qos/qos-classification-policy/rule/"),
            ("l2nmTpQosMatch",f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/qos/qos-classification-policy/rule/match-flow/"),
            ("l2nmQosProf",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/qos/qos-profile/"),
            ("l2nmTpMac",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/service/mac-policies/"),
            ("l2nmOam",      f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/ethernet-service-oam/"),
            ("l2nmOamCfm",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/ethernet-service-oam/cfm-802.1-ag/"),
            ("l2nmVpws",     f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/vpws-service-instance/"),
            ("l2nmVpwsLoc",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/vpws-service-instance/local-vsi-auto/"),
            ("l2nmVpwsRem",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/vpn-network-accesses/vpn-network-access/vpws-service-instance/remote-vsi-auto/"),
            ("l2nmGlbProf",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/global-parameters-profiles/"),
            ("l2nmGlbProfD", f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/global-parameters-profiles/global-parameters-profile/"),
            ("l2nmGlbMac",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/global-parameters-profiles/global-parameters-profile/mac-policies/"),
            ("l2nmNdProf",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/active-global-parameters-profiles/"),
            ("l2nmNdProfD",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/active-global-parameters-profiles/global-parameters-profile/"),
            ("l2nmNdMac",    f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/active-global-parameters-profiles/global-parameters-profile/mac-policies/"),
            ("l2nmNdEvpn",   f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/signaling-option/evpn-policies/"),
            ("l2nmNdEvpnArp",f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/signaling-option/evpn-policies/arp-proxy/"),
            ("l2nmSigQinQ",  f"{base}/ietf-l2vpn-ntw/l2vpn-ntw/vpn-services/vpn-service/vpn-nodes/vpn-node/signaling-option/ldp-or-l2tp/qinq/"),
            ("l2nmId",       f"{base}/identity/ietf-l2vpn-ntw/"),

            # ── L2VPN Service Model / L2SVC (RFC 8466)
            ("l2svc",        f"{base}/ietf-l2vpn-svc/"),
            ("l2svcSites",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/"),
            ("l2svcDevs",    f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/devices/"),
            ("l2svcDev",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/devices/device/"),
            ("l2svcDevMgmt", f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/devices/device/management/"),
            ("l2svcLocs",    f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/locations/"),
            ("l2svcLoc",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/locations/location/"),
            ("l2svcTps",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/"),
            ("l2svcTp",      f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/"),
            ("l2svcOam",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/oam/"),
            ("l2svcOamCfm",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/oam/cfm-8021-ag/"),
            ("l2svcLacp",    f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/connection/lag-interfaces/lag-interface/lacp/"),
            ("l2svcTpSvc",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/"),
            ("l2svcTpQosP",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/"),
            ("l2svcTpQosRule",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-classification-policy/rule/"),
            ("l2svcTpQosMatch",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-classification-policy/rule/match-flow/"),
            ("l2svcTpQosProf",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-profile/"),
            ("l2svcTpQosCls",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-profile/classes/"),
            ("l2svcTpBw",    f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/service/qos/qos-profile/classes/class/"),
            ("l2svcDiv",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/access-diversity/"),
            ("l2svcCons",    f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/access-diversity/constraints/"),
            ("l2svcCon",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/access-diversity/constraints/constraint/"),
            ("l2svcTgt",     f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/access-diversity/constraints/constraint/target/"),
            ("l2svcAccessDiv",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/access-diversity/groups/"),
            ("l2svcAccessCons",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-network-accesses/site-network-access/access-diversity/constraints/constraint/target/group/"),
            ("l2svcSiteSvc", f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/"),
            ("l2svcSiteQosP",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/"),
            ("l2svcSiteQosRule",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-classification-policy/rule/"),
            ("l2svcSiteQosMatch",f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-classification-policy/rule/match-flow/"),
            ("l2svcQosProf", f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-profile/"),
            ("l2svcQosCls",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-profile/classes/"),
            ("l2svcSiteBw",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/service/qos/qos-profile/classes/class/"),
            ("l2svcSiteDiv", f"{base}/ietf-l2vpn-svc/l2vpn-svc/sites/site/site-diversity/groups/"),
            ("l2svcVpnSvc",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/vpn-services/vpn-service/"),
            ("l2svcFrame",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/vpn-services/vpn-service/frame-delivery/"),
            ("l2svcBumDel",  f"{base}/ietf-l2vpn-svc/l2vpn-svc/vpn-services/vpn-service/frame-delivery/bum-deliveries/"),
            ("l2svcCloud",   f"{base}/ietf-l2vpn-svc/l2vpn-svc/vpn-services/vpn-service/cloud-accesses/"),
            ("l2svcVpnProfs",f"{base}/ietf-l2vpn-svc/l2vpn-svc/vpn-profiles/"),
            ("l2svcValidProv",f"{base}/ietf-l2vpn-svc/l2vpn-svc/vpn-profiles/valid-provider-identifiers/"),
            ("l2svcId",      f"{base}/identity/ietf-l2vpn-svc/"),

            # ── Base Network & Topology (RFC 8345)
            ("nw",           f"{base}/ietf-network/"),
            ("ntTp",         f"{base}/ietf-network-topology/termination-point/"),
            ("ntLink",       f"{base}/ietf-network-topology/link/"),
        ]

        bound = 0
        for prefix, ns_uri in curated:
            ns = Namespace(ns_uri)
            for g in (self.graph, self.shacl_graph):
                try:
                    g.bind(prefix, ns, override=False)
                    bound += 1
                except Exception:
                    pass

        log.info(f"  Bound {bound // 2} curated ontology namespace prefixes")

    # Namespaces <base>/<kind>/<module>/ get the kind as a suffix (ieeeDoTyGrp, ieeeDoTyId), so a module's
    # grouping/identity/type namespaces are told apart by name rather than by a counter.
    _KIND_SUFFIXES: Dict[str, str] = {
        'grouping': 'Grp', 'identity': 'Id', 'types': 'Ty', 'typedef': 'Td',
        'feature': 'Ft', 'notification': 'Notif', 'shapes': 'Shp', 'module': 'Mod',
    }

    def _autobind_missing_prefixes(self) -> None:
        """Guarantee every URI in the graph serialises as prefix:localName (no full IRIs).

        Namespaces are collected first and named in sorted order, so the same input always gives the
        same prefix for the same namespace (set iteration order changes with the hash seed)."""
        registered: Dict[str, str] = {}
        for g in (self.graph, self.shacl_graph):
            for pfx, ns in g.namespaces():
                registered[str(ns)] = str(pfx)
        self._used_auto_prefixes.update(registered.values())

        base = self.base_uri.rstrip('/') + '/'
        missing: Set[str] = set()
        for g in (self.graph, self.shacl_graph):
            for term in set(g.subjects()) | set(g.objects()) | set(g.predicates()):
                if not isinstance(term, URIRef):
                    continue
                uri_str = str(term)
                if not uri_str.startswith(base):
                    continue
                slash_pos = uri_str.rfind('/')
                if slash_pos < len(base):
                    continue
                ns = uri_str[:slash_pos + 1]
                if ns not in registered:
                    missing.add(ns)

        names = self._name_namespaces(sorted(missing))
        for ns in sorted(missing):
            ns_obj = Namespace(ns)
            for gr in (self.graph, self.shacl_graph):
                gr.bind(names[ns], ns_obj, override=False)

        log.info(f"  Auto-bound {len(missing)} missing namespace prefixes")

    def _ns_parts(self, namespace_uri: str) -> List[str]:
        rel = namespace_uri[len(self.base_uri):].strip('/')
        return [p for p in rel.split('/') if p]

    def _kind_suffix(self, parts: List[str]) -> str:
        return self._KIND_SUFFIXES[parts[0]] if len(parts) == 2 and parts[0] in self._KIND_SUFFIXES else ''

    def _short_prefix(self, parts: List[str]) -> str:
        """Short form: 'termination-point-attributes' -> 'termPoAt' (+ kind suffix)."""
        if not parts:
            return 'p'
        words = parts[-1].split('-')
        abbrev = words[0][:4] + ''.join(w[:2].capitalize() for w in words[1:])
        return (abbrev + self._kind_suffix(parts)) or 'p'

    @staticmethod
    def _camel(segment: str, is_module: bool = False) -> str:
        """'l2-link-attributes' -> 'l2LinkAttributes'; module segments drop a leading 'ietf-'."""
        words = [w for w in segment.split('-') if w]
        if is_module and len(words) > 1 and words[0] == 'ietf':
            words = words[1:]
        name = words[0] + ''.join(w[:1].upper() + w[1:] for w in words[1:]) if words else 'p'
        return name if name[:1].isalpha() else 'p' + name

    def _name_namespaces(self, namespaces: List[str]) -> Dict[str, str]:
        """Prefix for each namespace. A namespace whose short form is unique keeps it; namespaces whose
        short forms collide (with each other or a curated prefix) are named in full: by their last
        segment, and where that is shared, qualified by the nearest ancestor segment that differs
        ('networkDestination' / 'networkStateDestination'). A counter is only the last resort."""
        parts = {ns: self._ns_parts(ns) for ns in namespaces}
        groups: Dict[str, List[str]] = defaultdict(list)
        for ns in namespaces:
            groups[self._short_prefix(parts[ns])].append(ns)

        names: Dict[str, str] = {}
        for short in sorted(groups):
            members = groups[short]
            if len(members) == 1 and short not in self._used_auto_prefixes:
                names[members[0]] = self._unique_prefix(short)
                continue
            for ns in members:
                names[ns] = self._unique_prefix(self._qualified_prefix(parts[ns], [parts[o] for o in members if o != ns]))
        return names

    def _qualified_prefix(self, parts: List[str], others: List[List[str]]) -> str:
        if not parts:
            return 'p'
        full = lambda ps: self._camel(ps[-1], is_module=len(ps) == 1) + self._kind_suffix(ps)
        last = full(parts)
        rivals = [o for o in others if o and full(o) == last]
        for k in range(1, len(parts)):
            seg = parts[-1 - k]
            if all(len(r) <= k or r[-1 - k] != seg for r in rivals):
                if not rivals:
                    return last
                return self._camel(seg, is_module=(k == len(parts) - 1)) + last[:1].upper() + last[1:]
        return last

    def _unique_prefix(self, candidate: str) -> str:
        if candidate not in self._used_auto_prefixes:
            self._used_auto_prefixes.add(candidate)
            return candidate
        i = 2
        while f'{candidate}{i}' in self._used_auto_prefixes:
            i += 1
        result = f'{candidate}{i}'
        self._used_auto_prefixes.add(result)
        return result


class YANGToHTML:
    """Generates an HTML Tree view of the parsed YANG modules."""
    def __init__(self, modules: Dict[str, Any]):
        self.modules = modules
        self.css = """
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f9f9f9; padding: 20px; }
            .module-box { background: white; border: 1px solid #ddd; padding: 15px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
            h2 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 5px; font-size: 1.2em; }
            ul { list-style-type: none; padding-left: 20px; border-left: 1px solid #eee; }
            li { margin: 5px 0; }
            .keyword { font-weight: bold; color: #d35400; font-size: 0.9em; text-transform: uppercase; margin-right: 5px; }
            .arg { font-weight: 600; color: #2980b9; }
            .type { color: #7f8c8d; font-style: italic; font-size: 0.85em; margin-left: 10px; }
            .desc { color: #555; font-size: 0.85em; display: block; margin-left: 20px; border-left: 2px solid #eee; padding-left: 5px; margin-top: 2px; }
            .container > .keyword { color: #16a085; }
            .list > .keyword { color: #f39c12; }
            .leaf > .keyword { color: #27ae60; }
            .augment > .keyword { color: #8e44ad; }
            .grouping > .keyword { color: #2c3e50; }
        </style>
        """

    def generate(self, output_filename: str):
        html = ["<!DOCTYPE html><html><head><title>YANG Parse Tree</title>"]
        html.append(self.css)
        html.append("</head><body><h1>YANG Parse Tree</h1>")
        for name in sorted(self.modules.keys()):
            module = self.modules[name]
            html.append(f"<div class='module-box'><h2>Module: {name}</h2><ul>")
            html.append(self._render_stmts(module.substmts))
            html.append("</ul></div>")
        html.append("</body></html>")
        with open(output_filename, 'w', encoding='utf-8') as f:
            f.write("".join(html))
        log.info(f"✓ HTML Tree saved to: {output_filename}")

    def _render_stmts(self, substmts):
        output = []
        if not substmts: return ""
        for stmt in substmts:
            keyword = stmt.keyword
            arg = stmt.arg if hasattr(stmt, 'arg') else ""
            if keyword in ['description', 'reference', 'organization', 'contact', 'revision']:
                continue
            css_class = keyword if keyword in ['container', 'list', 'leaf', 'augment', 'grouping'] else 'other'
            type_str = ""
            type_stmt = stmt.search_one('type')
            if type_stmt and hasattr(type_stmt, 'arg'):
                type_str = f'<span class="type">({type_stmt.arg})</span>'
            desc_str = ""
            desc_stmt = stmt.search_one('description')
            if desc_stmt and hasattr(desc_stmt, 'arg'):
                brief = desc_stmt.arg.split('\n')[0][:60]
                desc_str = f'<span class="desc">"{brief}..."</span>'
            output.append(f"<li class='{css_class}'>")
            output.append(f"<span class='keyword'>{keyword}</span>")
            output.append(f"<span class='arg'>{arg}</span>")
            output.append(type_str)
            output.append(desc_str)
            if hasattr(stmt, 'substmts') and stmt.substmts:
                if keyword not in ['leaf', 'leaf-list', 'typedef']:
                    children_html = self._render_stmts(stmt.substmts)
                    if children_html:
                        output.append(f"<ul>{children_html}</ul>")
            output.append("</li>")
        return "".join(output)


class ABoxConnectivityEnricher:
    """
    Post-processing pass that reads an existing ABox TTL file and materialises
    RDF-star upstream connectivity triples for every cable instance.

    For each cable where both a Z-end device and an A-end device can be resolved:
      1. Adds a base triple:  <z_device> ex:hasUpstreamDevice <a_device>
      2. Adds its inverse:    <a_device> ex:hasDownstreamDevice <z_device>
      3. Appends an RDF-star annotation block (Turtle* syntax):
             <<<z_device> ex:hasUpstreamDevice <a_device>>>
                 ex:viaCable  <cable> ;
                 ex:cableRole <role> .

    The output is a valid Turtle* file (.ttls) that Stardog loads natively,
    enabling the single-line traversal query:
        ?start ex:hasUpstreamDevice+ ?target .

    Usage (standalone):
        python yang4owl.py --abox-enrich data.ttl --abox-out data_enriched.ttls

    Usage (programmatic):
        enricher = ABoxConnectivityEnricher("data.ttl", "http://example.org/ontology")
        enricher.enrich("data_enriched.ttls")
    """

    def __init__(self, abox_file: str, base_uri: str = "http://example.org/ontology"):
        self.abox_file = Path(abox_file)
        self.base_uri  = base_uri.rstrip('/')
        self.ex        = Namespace(self.base_uri + '/')

        _ni_base       = f"{self.base_uri}/ietf-network-inventory/network-inventory/"
        self.CAB_NS    = Namespace(f"{_ni_base}cable/")
        self.NWI_NS    = Namespace(_ni_base)
        self.PASS_ID   = Namespace(f"{self.base_uri}/identity/ietf-nwi-passive-inventory/")

    # ── Public API ────────────────────────────────────────────────────────────

    def enrich(self, output_file: str) -> int:
        """
        Reads self.abox_file, materialises shortcut triples, and writes a
        Turtle* file to output_file.  Returns the count of links materialised.
        """
        log.info(f"\n{'='*60}")
        log.info(" ABoxConnectivityEnricher  v4.7.35")
        log.info(f" Input : {self.abox_file}")
        log.info(f" Output: {output_file}")
        log.info(f"{'='*60}")

        g = Graph()
        g.parse(str(self.abox_file), format='turtle')
        log.info(f" Loaded {len(g):,} triples from ABox.")

        links = self._materialise_links(g)
        self._write_turtle_star(g, links, output_file)

        log.info(f" ✓ Materialised {len(links):,} upstream device links.")
        log.info(f" ✓ Turtle* written → {output_file}\n")
        return len(links)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _materialise_links(self, g: Graph) -> list:
        """
        Iterates over every nwi:cable individual, resolves Z-end and A-end
        devices, adds base shortcut triples to g, and returns the full list
        of (z_device, a_device, cable, cable_role) tuples.
        """
        ne_ref       = self.ex["ne-ref"]
        device_ref   = self.ex["device-ref"]
        has_a_end    = self.CAB_NS["hasAEnd"]
        has_z_end    = self.CAB_NS["hasZEnd"]
        cable_type   = self.NWI_NS["cable"]
        cable_role_p = self.ex["cable-role"]
        has_upstream = self.ex["hasUpstreamDevice"]
        has_down     = self.ex["hasDownstreamDevice"]

        cables = list(g.subjects(RDF.type, cable_type))
        log.info(f" Found {len(cables):,} cable instances.")

        links = []
        skipped = 0

        for cable in cables:
            z_end_node = g.value(cable, has_z_end)
            a_end_node = g.value(cable, has_a_end)
            if not z_end_node or not a_end_node:
                skipped += 1
                continue

            z_device = g.value(z_end_node, ne_ref) or g.value(z_end_node, device_ref)
            a_device = g.value(a_end_node, ne_ref) or g.value(a_end_node, device_ref)
            if not z_device or not a_device:
                skipped += 1
                continue

            cable_role = g.value(cable, cable_role_p)   # may be None

            # Materialise base shortcut triples into the graph
            g.add((z_device, has_upstream, a_device))
            g.add((a_device, has_down,     z_device))

            links.append((z_device, a_device, cable, cable_role))

        if skipped:
            log.warning(f" {skipped} cable(s) skipped (missing end or device reference).")
        return links

    def _write_turtle_star(self, g: Graph, links: list, output_file: str) -> None:
        """
        Serialises g as Turtle, then appends the RDF-star <<...>> annotation
        blocks for every link.  The combined output is valid Turtle* (RDF-star).
        """
        # ── 1. Serialise base graph (includes the new shortcut triples) ───
        base_ttl = g.serialize(format='turtle')

        # ── 2. Build a compact-URI helper from the graph's bound prefixes ──
        prefix_map: Dict[str, str] = {}
        for pfx, ns in g.namespaces():
            prefix_map[str(ns)] = str(pfx)
        # Ensure ex: is always resolvable
        prefix_map.setdefault(self.base_uri + '/', 'ex')

        def _compact(uri: URIRef) -> str:
            s = str(uri)
            # Longest-prefix match
            best_pfx, best_ns = None, ''
            for ns_str, pfx in prefix_map.items():
                if s.startswith(ns_str) and len(ns_str) > len(best_ns):
                    best_ns, best_pfx = ns_str, pfx
            if best_pfx is not None:
                local = s[len(best_ns):]
                # Only abbreviate if local part is a valid NCName (no slashes etc.)
                if local and '/' not in local and '#' not in local:
                    return f"{best_pfx}:{local}"
            return f"<{s}>"

        # ── 3. Build RDF-star annotation blocks ───────────────────────────
        rdfstar_lines: List[str] = [
            "",
            "# " + "─" * 72,
            "# RDF-star annotations: ex:viaCable and ex:cableRole per upstream hop",
            "# Load this file in Stardog as Turtle* (content-type: text/turtle*)",
            "# " + "─" * 72,
        ]

        for z_dev, a_dev, cable, role in links:
            zc = _compact(z_dev)
            ac = _compact(a_dev)
            cc = _compact(cable)
            rdfstar_lines.append("")
            rdfstar_lines.append(f"<<{zc} ex:hasUpstreamDevice {ac}>>")
            if role:
                rc = _compact(role)
                rdfstar_lines.append(f"    ex:viaCable  {cc} ;")
                rdfstar_lines.append(f"    ex:cableRole {rc} .")
            else:
                rdfstar_lines.append(f"    ex:viaCable  {cc} .")

        # ── 4. Write combined Turtle* output ──────────────────────────────
        out = Path(output_file)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(base_ttl + "\n".join(rdfstar_lines) + "\n", encoding='utf-8')


# ── Layered YANG repository support ──────────────────────────────────────────

def _yang_module_name(path: Path) -> str:
    m = re.search(r'^\s*(?:sub)?module\s+([\w.-]+)', path.read_text(encoding='utf-8'), re.M)
    return m.group(1) if m else path.stem

def resolve_output_path(path: str, output_dir: str) -> str:
    """Place a bare file name (no directory part) inside output_dir.

    A path that already has a directory component, or is absolute, is used as given.
    """
    if str(path).endswith('/'):
        return str(path)
    pth = Path(path)
    if pth.is_absolute() or pth.parent != Path('.'):
        return str(pth)
    return str(Path(output_dir) / pth)


def stage_yang_root(root: Path, layer: Optional[int], only: Optional[List[str]], dest: Path) -> List[str]:
    """Copy the selected YANG files from a layered repository into `dest`.

    Layout:  <root>/common/            shared types (always included)
             <root>/layerN-*/          one folder per layer, N = 1, 2, ...
             <root>/<other>/           extension sets (e.g. simap), only reachable via `only`

    layer=None  -> common + every layerN-* folder (single combined ontology)
    layer=N     -> common + layer1..layerN
    only=[FILE..] -> those modules plus their transitive imports/includes, searched in ALL folders
    """
    root = Path(root)
    layer_dirs = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = re.match(r'layer(\d+)-', d.name)
        if m: layer_dirs[int(m.group(1))] = d
    common = root / 'common'

    if only:
        search = ([common] if common.is_dir() else []) + list(layer_dirs.values()) + \
                 [d for d in sorted(root.iterdir()) if d.is_dir() and d not in layer_dirs.values() and d != common]
    else:
        wanted = [n for n in sorted(layer_dirs) if layer is None or n <= layer]
        search = ([common] if common.is_dir() else []) + [layer_dirs[n] for n in wanted]

    by_file: Dict[str, Path] = {}
    for d in search:
        for f in sorted(d.glob('*.yang')):
            if f.name in by_file:
                if by_file[f.name].read_bytes() != f.read_bytes():
                    log.warning(f" {f.name} exists in several folders with different content; using {by_file[f.name]}")
                continue
            by_file[f.name] = f

    if only:
        by_module: Dict[str, Path] = {}
        for f in by_file.values():
            by_module.setdefault(_yang_module_name(f), f)
        todo = []
        for name in only:
            start = next((f for f in by_file.values() if f.name == name), None) or by_module.get(Path(name).stem)
            if start is None:
                raise SystemExit(f"ERROR: --only module '{name}' not found under {root}")
            todo.append(start)
        keep: Dict[str, Path] = {}
        while todo:
            f = todo.pop()
            if f.name in keep: continue
            keep[f.name] = f
            for dep in re.findall(r'^\s*(?:import|include)\s+([\w.-]+)\s*[;{]', f.read_text(encoding='utf-8'), re.M):
                if dep not in by_module:
                    log.warning(f" Import '{dep}' of {f.name} not found under {root}")
                else:
                    todo.append(by_module[dep])
        by_file = keep

    dest.mkdir(parents=True, exist_ok=True)
    for name, f in by_file.items():
        shutil.copy(f, dest / name)
    return sorted(by_file)


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Convert YANG modules to OWL RDF ontology with separated SHACL validation.\n'
            'Also supports ABox RDF-star enrichment (--abox-enrich) as a standalone pass.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── TBox / ontology generation ────────────────────────────────────────────
    parser.add_argument('yang_dir',       nargs='?', default=None, help='Directory containing YANG files')
    parser.add_argument('output_file',    nargs='?', default=None, help='Output RDF/Turtle TBox file')
    parser.add_argument('--yang-dir',     dest='yang_dir_opt',    default=None, help='Directory containing YANG files')
    parser.add_argument('--output',       dest='output_file_opt', default=None, help='Output RDF/Turtle TBox file (a bare file name is written into --output-dir)')
    parser.add_argument('--output-dir',   dest='output_dir', default='output',
                        help="Directory for generated files given as bare names, i.e. --output / --html without a directory part (default: output). A path that includes a directory is used as given.")
    parser.add_argument('--modules',      default='simap-yang.yang', help='Main YANG module to process')
    parser.add_argument('--base-uri',     default='http://example.org/ontology', help='Base URI (namespace) for the generated ontology; must match the namespace used by your ABox data')
    parser.add_argument('--verbose',      action='store_true', help='Enable verbose debug logging')
    parser.add_argument('--features', action='append', default=None, metavar='MODULE:FEATURE[,FEATURE...]',
                        help='Supported features of a module (as pyang --features); repeatable. A listed module supports '
                             'only the features named (MODULE: for none); unlisted modules support all. Nodes whose '
                             'if-feature is false are not converted.')
    parser.add_argument('--raw',          action='store_true', dest='raw_mode', help='Skip custom TBox semantic overlays for a raw YANG-to-OWL conversion')
    parser.add_argument('--html',         dest='html_output', default=None,
                        help='Optional: output path for HTML parse-tree visualisation')
    layer_grp = parser.add_argument_group('Layered YANG repository',
        'Select YANG inputs from a layered repository (common/, layer1-*/, layer2-*/, ... plus extension folders) instead of one flat --yang-dir.')
    layer_grp.add_argument('--yang-root', default=None, help='Root of a layered YANG repository')
    layer_grp.add_argument('--layer', default='all',
                           help="With --yang-root: 'all' (default) = one combined ontology of common + every layer; N = common + layers 1..N")
    layer_grp.add_argument('--only', nargs='+', action='extend', default=None, metavar='MODULE.yang',
                           help='With --yang-root: convert only these modules (one or more, space separated, or repeat --only) and their transitive imports (searched in every folder)')

    # ── ABox RDF-star enrichment (standalone pass) ────────────────────────────
    abox_grp = parser.add_argument_group(
        'ABox RDF-star enrichment',
        'Reads an existing ABox TTL, materialises ex:hasUpstreamDevice shortcuts\n'
        'and writes RDF-star <<>> annotations (Turtle* output).  Can be run without\n'
        'the YANG conversion step by omitting yang_dir / output_file.'
    )
    abox_grp.add_argument(
        '--abox-enrich', dest='abox_enrich', default=None, metavar='ABOX.ttl',
        help='ABox TTL file to enrich with RDF-star upstream connectivity triples'
    )
    abox_grp.add_argument(
        '--abox-out', dest='abox_out', default=None, metavar='ENRICHED.ttls',
        help='Output path for the enriched Turtle* ABox (default: <input>_enriched.ttls)'
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Mode A: ABox-only enrichment (no YANG conversion needed) ─────────────
    if args.abox_enrich and not (args.yang_dir or args.yang_dir_opt or args.output_file or args.output_file_opt):
        abox_in  = args.abox_enrich
        abox_out = args.abox_out or str(Path(abox_in).with_suffix('')) + '_enriched.ttls'
        enricher = ABoxConnectivityEnricher(abox_in, args.base_uri)
        enricher.enrich(abox_out)
        return

    # ── Mode B: Full YANG → TBox conversion ───────────────────────────────────
    yang_dir    = args.yang_dir_opt    or args.yang_dir    or 'simap-yang'
    _stage_tmp  = None
    if args.yang_root:
        layer_n = None if str(args.layer).lower() == 'all' else int(args.layer)
        _stage_tmp = tempfile.TemporaryDirectory(prefix='yang4owl-')
        staged = stage_yang_root(Path(args.yang_root), layer_n, args.only, Path(_stage_tmp.name))
        log.info(f" Layered root   : {args.yang_root} (layer={args.layer}, only={args.only}) -> {len(staged)} modules")
        yang_dir = _stage_tmp.name
        if args.only:
            args.modules = args.only[0]
    output_file = resolve_output_path(args.output_file_opt or args.output_file or 'simap-ontology.ttl', args.output_dir)
    output_is_dir_spec = output_file.endswith('/')
    if args.html_output:
        args.html_output = resolve_output_path(args.html_output, args.output_dir)
    output_path = Path(output_file)

    if output_path.is_dir():
        log.warning("Output path is a directory; writing file inside it.")
        output_file = str(output_path / 'simap-ontology.ttl')
    elif output_is_dir_spec:
        output_path.mkdir(parents=True, exist_ok=True)
        output_file = str(output_path / 'simap-ontology.ttl')
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("Configuration:")
    log.info(f" YANG directory : {yang_dir}")
    log.info(f" Output file    : {output_file}")
    log.info(f" Main module    : {args.modules}")
    log.info(f" Base URI       : {args.base_uri}")
    log.info(f" Raw Mode       : {args.raw_mode}")
    log.info("")

    features = None
    if args.features:
        features = {}
        for spec in args.features:
            mod, _, names = spec.partition(':')
            features.setdefault(mod, set()).update(n for n in names.split(',') if n)
    converter = YANGToOWL(yang_dir, args.base_uri, raw_mode=args.raw_mode, features=features)
    converter.convert(args.modules, output_file)

    if args.html_output:
        html_path = Path(args.html_output)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_gen = YANGToHTML(converter.resolver.modules)
        html_gen.generate(str(html_path))

    # ── Mode C: TBox conversion + ABox enrichment in one run ─────────────────
    if args.abox_enrich:
        abox_in  = args.abox_enrich
        abox_out = args.abox_out or str(Path(abox_in).with_suffix('')) + '_enriched.ttls'
        enricher = ABoxConnectivityEnricher(abox_in, args.base_uri)
        enricher.enrich(abox_out)


if __name__ == "__main__":
    main()