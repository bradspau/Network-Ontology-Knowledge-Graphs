# YANG → OWL Knowledge Graph: Fibre Access Network — Physical, Topology, and Service Layers

> **Translating IETF YANG models into a semantically enriched OWL/RDF knowledge graph spanning physical fibre infrastructure (OSP) and L2 network topology (RFC 8345 / RFC 8944) — enabling SPARQL traversal from an IEEE 802.1ad S-VLAN service down to the physical cables that carry it, and from ONT devices upstream to ODF endpoints.**

> **Data contained within the project is real valid data from a network build. Rather than made up or synthesised data. The issues and problems associated with modelling with YANG are there for real world issues.**

---

## Running the TBox Converter

### Setup

Python 3.9+:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # pyang (YANG parser) + rdflib (RDF graph/Turtle)
```

### Generate the TBox

YANG sources live in `yang/`, organised in layer folders plus an extension folder:

```
yang/
├── common/                    # shared modules: yang-types, inet-types, ietf-interfaces, iana-if-type,
│   │                          #   iana-hardware, geo-location
│   └── archive/               # routing-types, RFC 8519 packet-fields + ethertypes (used only by the archived VPN models)
├── layer1-physical/           # inventory, passive inventory, location, hardware, power & energy
├── layer2-topology/           # RFC 8345 network/topology (+ -state), RFC 8944 L2 topology (+ -state), IEEE 802.1Q types
├── layer3-network-service/
│   └── archive/               # RFC 9291 l2vpn-ntw, vpn-common, ethernet-segment, iana-*, netconf-acm
├── layer4-customer-service/
│   └── archive/               # RFC 8466 l2vpn-svc
└── simap/                     # SIMAP drafts (extension): ietf-simap-topology (draft-havel-nmop-simap-yang-04),
                               #   ietf-simap-features (draft-havel-nmop-simap-features-yang-01)
```

Layers are a bundling convention. A module may import only from its own or a lower layer.

**Archived models.** `archive/` folders hold modules that the ontology and the ABox no longer use. The broadband service is an IEEE 802.1ad S-VLAN delivered to the BNG (an RFC 8944 L2 topology concern), not an L2VPN, so the RFC 9291 / RFC 8466 VPN models and the common modules only they imported were archived. Module discovery is one folder deep, so `--layer` and `--only` never see archived files: layers 3 and 4 are currently empty and `--layer 3` / `--layer 4` give the same ontology as `--layer 2`. The test suite still converts the archived models from a temporary root (`tests/conftest.py`, `archived` fixture), because they exercise converter features the active models don't. To bring a module back, move it up out of `archive/` (the layering test checks its imports).

`--yang-root yang` selects the layered repository, and one of `--layer` / `--only` selects what to convert:

| Option | Converts |
|---|---|
| `--layer all` (default) | `common/` + every layer, as **one combined ontology** |
| `--layer N` | `common/` + layers 1..N |
| `--only MODULE.yang [MODULE.yang ...]` | one or more modules plus their transitive imports (searched in every folder, including `simap/`) into **one** ontology |

#### Combined ontology (all layers)

```bash
# The committed output/ietf-model-python2.* (single combined ontology, all layers)
python3 yang4owl.py --yang-root yang --layer all \
    --modules ietf-ni-location.yang \
    --base-uri http://www.huawei.com/ontology \
    --output ietf-model-python2.ttl --html ietf-model-python2.html

# Layers 1-2 only (physical + topology)
python3 yang4owl.py --yang-root yang --layer 2 --base-uri http://www.huawei.com/ontology --output layer2.ttl
```

#### A single module (plus its imports)

```bash
# RFC 8345 network-topology only (+ ietf-network, ietf-inet-types)
python3 yang4owl.py --yang-root yang --only ietf-network-topology@2018-02-26.yang \
    --base-uri http://www.huawei.com/ontology \
    --output ietf-network-topology@2018-02-26-python2.ttl --html ietf-network-topology@2018-02-26.html
```

#### Output files and options

Each run writes `<name>.ttl`, `<name>.shacl` and, with `--html`, a parse-tree HTML file.

- **Output location.** Generated files go into **`output/`** by default: a bare file name given to `--output` / `--html` is written to `--output-dir` (default `output`, created if missing). Use `--output-dir <dir>` to change it, or pass a path that includes a directory (`--output build/x.ttl`) or an absolute path to bypass it. The committed `output/` files are the results of the commands in this section.
- **Namespace.** `--base-uri` is an input: use the namespace your ABox uses (`http://www.huawei.com/ontology` for the committed data).
- **The `ex:` pragmatics overlay.** The terms derived from YANG describe what the IETF models *say*. On top of them the converter adds a small set of `ex:` terms that describe how the graph is *used*: `ex:ne-ref`, `ex:device-ref` and `ex:component-ref` (typed links from topology and cable ends to inventory), `ex:rolePriority` (cable-role ordering for upstream traversal), `ex:logicallyConnectedTo` (the ONT-to-OLT link YANG cannot express) and `ex:rank`. This overlay is not part of the IETF models; it is a pragmatic layer added over the IETF-derived graph, deliberately referring to IETF classes by their generated URIs. Add `--raw` to leave it out and get the plain YANG-to-OWL conversion.

`--modules` only names the "main" module for logging in a `--layer` run; it does not restrict what is converted (use `--only` for that). The older flat form `--yang-dir <dir>` still works and converts every `.yang` file in that directory.

Module names in the generated URIs come from the **file name** (version suffix removed), not from the `module` statement, so keep file names equal to their module names.

Layer outputs are close to, but not strictly, additive: leaf properties are named by leaf name only, so when a same-named leaf appears in another module the `isDefinedBy` attribution can change (a handful of triples per layer).

#### SIMAP ontology

The SIMAP modules are IETF drafts held in `yang/simap/`, outside the layer folders, so `--layer` never includes them. Generate a SIMAP ontology explicitly with `--only`; its imports (`ietf-network`, `ietf-network-topology`, `ietf-yang-types`, `ietf-inet-types`) are found automatically in the other folders:

```bash
# SIMAP core topology (draft-havel-nmop-simap-yang-04)  ->  692 TBox / 535 SHACL triples
python3 yang4owl.py --yang-root yang --only ietf-simap-topology.yang \
    --base-uri http://www.huawei.com/ontology \
    --output ietf-simap-topology-04-python2.ttl --html ietf-simap-topology-04.html

# SIMAP additional features (draft-havel-nmop-simap-features-yang-01)  ->  645 TBox / 614 SHACL triples
python3 yang4owl.py --yang-root yang --only ietf-simap-features.yang \
    --base-uri http://www.huawei.com/ontology \
    --output ietf-simap-features-01-python2.ttl --html ietf-simap-features-01.html
```

`--only` takes one or more modules, so SIMAP can be generated per module (above) or as one combined ontology:

```bash
# SIMAP topology + features together in one ontology (space separated, or repeat --only)
python3 yang4owl.py --yang-root yang --only ietf-simap-topology.yang ietf-simap-features.yang \
    --base-uri http://www.huawei.com/ontology --output ietf-simap-python2.ttl --html ietf-simap.html
```

The combined output (879 TBox / 762 SHACL triples) is the union of the two separate TBoxes: of their non-blank triples (692 + 645, 457 shared) none is lost or added, except that the `rdfs:comment` of the generated `sharedDomain:` superclasses (`network-ref`, `node-ref`, `tp-ref`) counts the classes from both modules.

> **Issue in the SIMAP YANG drafts.** The two drafts overlap and neither is self-consistent as published:
> - **Duplicated content.** Both modules use prefix `st` and both define the same `simap-common` grouping and the same augments of `ietf-network` / `ietf-network-topology`. The topology draft (-04) also carried a leftover copy of the `network-category`, `live-network-ref` and `timestamp` augment that belongs in the features module; it referenced an identity (`st:network-category`) and the `yang:` prefix that the topology module does not define. That copy was removed from `ietf-simap-topology.yang`. This is the reason for the 457 shared triples when the two are combined.
> - **Syntax errors in the draft text** (not in the extraction): the `link-type-hybrid` description in the topology draft closes its string early (`"…combination of the other three"` followed by a paragraph with no `;`), and the features draft is missing the closing braces of `list linked-termination-point` and `list linked-node` and does not import `ietf-yang-types` / `ietf-inet-types`. Both drafts also give revision dates in an impossible `YYYY-DD-MM` form (`2026-27-10`, `2025-27-10`).
> - **`xym` extracts the wrong block.** Each draft contains an illustrative snippet (`module … { /* … other statements … */ }`) in an early section before the full module in the "YANG Module" section, and `xym` takes the snippet first.
>
> The corrections made are listed in the comment header at the top of each file in `yang/simap/`. Re-extract and re-check against any newer draft revision, since the authors may have fixed these.

To refresh the SIMAP modules from a newer draft revision, extract the YANG with [`xym`](https://pypi.org/project/xym/) (`mkdir` the destination first; `xym` does not create it). Check which module `xym` wrote: drafts contain an illustrative snippet (with `/* … other statements … */` placeholders) in the early sections as well as the full module in the "YANG Module" section, and `xym` may pick the snippet. Then validate with `pyang -p <dir-with-ietf-network-etc> <module>.yang` and fix any errors before using it.

#### Current outputs

Committed in `output/`; every `.ttl`/`.shacl` pair is reproduced exactly by the commands above (the combined SIMAP example writes `ietf-simap-python2.*`):

| Output | Source | Triples (TBox / SHACL) |
|---|---|---|
| `ietf-model-python2.*` | all layers + `common/` | 6,910 / 3,474 |
| `ietf-network-topology@2018-02-26-python2.*` | RFC 8345 network-topology + imports | 449 / 387 |
| `ietf-simap-topology-04-python2.*` | SIMAP core topology (draft -04) + imports | 692 / 535 |
| `ietf-simap-features-01-python2.*` | SIMAP features (draft -01) + imports | 645 / 614 |
| `ietf-simap-python2.*` | SIMAP topology + features in one ontology + imports | 879 / 762 |
| `simap-ontology-python.ttl` | same as the SIMAP topology TBox | 692 |

The combined TBox has no references to undefined classes, identities or groupings in the ontology namespace.

#### Notes and known limitations

- **Overlay references in partial TBoxes (by design).** The `ex:` pragmatics overlay always refers to the inventory classes it connects (`network-element`, `component`, `passive-device` and the cable `a-end` / `z-end` classes). A TBox built from only part of the YANG (network-topology only, SIMAP) therefore contains 7 references to inventory classes that are defined only in the combined TBox. They are defined in the combined TBox (and in any TBox that includes the inventory modules), which has no such references.
- **Shared leaf properties.** Leaf properties are named by leaf name (`ex:name`, `ex:id`, ...), not by YANG path, so one property can come from many leaves. Several `rdfs:domain`/`rdfs:range` values would mean their *intersection* in OWL, so a property used in more than one class gets a single generated superclass instead (`sharedDomain:<prop>`, `sharedRange:<prop>`), and each original class is `rdfs:subClassOf` it. This uses only named classes, which Stardog's SL reasoner supports (no `owl:unionOf`). Several datatype ranges are widened to `rdfs:Literal`; SHACL keeps the exact constraints per class, with one property shape per class and property (`<class>/shape.<prop>`), so different leaves that share a property name don't merge their constraints. If a leaf name is used by both object-valued leaves (leafref, identityref, enumeration, or a union whose members are all identityrefs) and literal-valued ones, `ex:<name>` keeps the literal meaning and the object leaves use `ex:<name>-ref`, except names listed in `SHARED_LEAF_PROPERTY_KIND` in `yang4owl.py`, which keep the object meaning (their literal leaves use `ex:<name>-value`). The split follows how the ABox uses each property. Per-path flags stay with the path's class: `owl:deprecated` and `ex:isStateData` (YANG `config false`, inherited from parent containers/lists as in YANG) are set on a container/list class for its own path, and on a shared leaf property only if *every* leaf using it is deprecated / state. Units work the same way: each class's SHACL property shape carries its leaf's YANG `units` (inherited from the typedef if the leaf has none) as `ex:unit`, e.g. `nwiGeo:shape.height ex:unit "meters"` and `niLocRack:shape.height ex:unit "millimeter"`, and the shared property has `ex:unit` only if all its leaves agree.
- **Type restrictions (RFC 7950 §9).** SHACL enforces every level of a typedef chain (a derived type narrows its base, §7.3.4), so a leaf's property shape carries the intersection of all `range`/`length` restrictions down to the built-in type. Several intervals (`1..4094 | 4096..max`, single values `1 | 2`) become an `sh:or` of one interval each; `min`/`max` are the built-in type's bounds. `length` counts characters for strings and octets for `binary` (base64, `xsd:base64Binary`), enforced on the encoded form by a pattern. All `pattern`s must match; `modifier invert-match` becomes `sh:not`. `decimal64` gets the value bounds implied by `fraction-digits` and a pattern allowing at most that many significant fraction digits. A `bits` value must be a space-separated set of the type's bit names (no repeats), using the most derived level that lists bits. Constructs the real models don't use are tested on `tests/fixtures/yang` (`tests/test_rfc7950_types.py`).
- **Features and deviations (RFC 7950 §7.20).** `--features MODULE:F1,F2` (repeatable, as in pyang) names the features a module supports (`MODULE:` for none; unlisted modules support all, the default). Statements whose `if-feature` expression (YANG 1.1 `and`/`or`/`not`) is false are not converted: data nodes, `uses`, `augment`, identities, enums and bits, including an `if-feature` added by `refine`; a feature's own `if-feature`s must hold too. Each feature is an individual `feature/<module>/<name>` with `ex:featureSupported`, and conditional classes, identities and SHACL property shapes carry `ex:ifFeature`. Deviations of every converted module are applied before conversion: `not-supported` removes the target, `add` / `replace` / `delete` edit its properties (type, units, default, config, mandatory, min/max-elements, must, unique). A target inside a `uses` is edited only there (the shared grouping is unchanged), a target added by an `augment` in that augment. Deviations apply only when the deviating module is converted (e.g. `--only <deviation-module>.yang`, which pulls in the target through its import).
- **Other RFC 7950 statements.** `default` becomes `sh:defaultValue` on the leaf's property shape (inherited from the typedef when the leaf has none; an enum individual or identity IRI for object-valued leaves); leaf-list defaults are `ex:yangDefault`, a choice's default case `ex:defaultCase` on the class's NodeShape. `ordered-by user` is recorded as `ex:orderedBy` (RDF keeps no order). `anyxml` / `anydata` are datatype properties with range `rdf:XMLLiteral` / `rdf:JSON` (RFC 7951 encoding) and the node's cardinality and must/when. Module-level `leaf-list`, `anyxml`, `anydata`, `uses` and `choice` are converted like a top-level leaf. `action` and nested `notification` are stub classes like `rpc` / `notification`, linked to their data class by `ex:operationOf`. A submodule's definitions belong to its module (URIs, prefixes via `belongs-to`; `ex:includesSubmodule`). Extension definitions are individuals `extension/<module>/<name>`; extension statements on a node are `ex:yangExtension "module:name argument"`. Each module IRI `module/<name>` carries `ex:yangVersion`, `owl:versionInfo` (latest revision), `ex:yangNamespace`, `ex:yangPrefix` and `ex:importsModule`; an import `revision-date` that differs from the loaded revision is logged. Enum individuals carry `ex:enumValue` and bits shapes `ex:bitPosition`; `error-app-tag` (and the `error-message` of range / length / pattern) is recorded on the SHACL constraint or shape.
- **YANG `must` / `when`.** Translated to SHACL `sh:sparql` constraints that report a node present while its condition is false: on leaves and containers/lists, on `augment` statements (the augmenting nodes exist only when it holds) and on `case` statements (context: the closest ancestor data node). Supported XPath (RFC 7950 §10): the full XPath 1.0 expression grammar (`or`/`and`, `=` `!=` `<` `<=` `>` `>=`, `+` `-` `*` `div` `mod`, unary minus, `|`), location paths over the class tree (absolute or relative; child, parent, self and ancestor(-or-self) axes; predicates; `current()/…`, `deref()/…`), and the functions `current`, `re-match`, `deref`, `derived-from(-or-self)`, `enum-value` (from `ex:enumValue` on enum individuals), `bit-is-set`, `boolean`, `not`, `true`, `false`, `string`, `concat`, `starts-with`, `contains`, `substring(-before/-after)`, `string-length`, `normalize-space`, `translate`, `number`, `floor`, `ceiling`, `round`, `local-name`, `name` and `count(…)` compared with a constant. Node-sets are graph patterns and comparisons are existential, as in XPath; a node holding an enum or identity IRI compares by the identity a literal names or by the individual's label. Not expressible in a SPARQL filter without aggregates or document order, so kept as an `ex:yangMust` / `ex:yangWhen` annotation (not enforced): `sum`, `last`, `position`, `id`, `lang`, `namespace-uri`, positional predicates and the descendant axes. Combined TBox: all 28 conditions enforced, 0 annotations (the archived VPN models, converted by the test suite, likewise translate all of theirs). Each constraint carries the YANG text as `ex:yangExpression`. An unprefixed identity in an XPath that its module doesn't define is looked up among the module's imports (RFC 9291 writes `'pbb-evpn'` for `vpn-common:pbb-evpn`).
- The `yang/simap/` modules are corrected copies of the draft YANG (see the SIMAP note above and the comment header in each file); re-check them when newer draft revisions are published.

---

### Testing the conversion

`tests/` is a pytest conformance suite. It regenerates the five committed outputs in a temporary directory (nothing is written to `output/`) and checks them against the YANG sources, the committed files, the ABox and this README. It covers YANG sources and layering, output reproducibility (compared as RDF graphs), TBox and SHACL invariants, YANG ↔ TBox correspondence, SHACL behaviour with pyshacl (typedef unions and patterns, identityrefs, list keys, must/when), the XPath → SPARQL translator, ABox conformance and the README queries. See [`tests/README.md`](tests/README.md).

```bash
source venv/bin/activate && pip install -r requirements-dev.txt   # adds pytest, pyshacl, pyoxigraph, pyflakes
python -m pytest tests                                            # ~3 minutes
```

After changing `yang4owl.py`, `yang/` or `data-sets/`: regenerate the outputs, update the counts above, and run the suite.

---

## Current YANG model constraints
There are a number of issues with the existing YANG data models that inhibited being able to trace a ONT to an actual OLT port in the experiment.
1. The Passive inventory model is a device connectivity model. This assumes that cables terminate at the enclosures.
2. The Passive Inventory model does not model fibres.
3. The passive inventory model assumes that there are defined in/out ports on passive devices.
4. New style passive inventory enclosures do not have defined in/out ports. They have defined physical ports that support multiple cables. Therefore they have physical ports and logical ports for cables. This is not enabled in the passive inventory model.
5. The passive and active inventory models utilise different device id definitions.
6. Internal or jumper cables are not defined in the YANG models. e.g. ODF jumper cables, ATB to NTD cables.
7. Modern enclosures are like an ODF underground and host splice trays and splitters and hence have components. Modelling does not permit components for passive devices, only active devices.
8. Modern enclosures enable splicing meaning that the physical topology and logical topology are different entities. As fibres are not modelled the logical topology cannot be defined.
9. As fibres are not defined, capacity — the logical and physical capacity of the enclosure — cannot be defined. Fulfilment where fibre is required to be understood that a logical path upstream therefore cannot be determined. Meaning that passive topology needs to be addressed outside of the YANG models for both fulfilment and assurance for services on devices.

---

## YANG Constraint Workarounds
1. Due to modern enclosures not having in/out port definitions the modelling creates a defined cable hierarchy to be able to transit upstream.
2. Cable role of `internal-cable` is defined and used for ATB to NTD cables.
3. Enclosure physical ports are modelled separately to the passive devices.
4. Given the IETF outside plant data only conveys physical topology rather than logical topology there is no mechanism available to connect active elements such as an ONT to an OLT via the cabling or topology. As a workaround a semantic overlay `ObjectProperty` was created (`ex:logicallyConnectedTo`) that can be utilised for defining that an ONT is logically connected to an OLT port.

---

## Background

- https://github.com/Huawei-IOAM/ietf-knowledge-graphs/tree/main - IETF124 hackathon creating semantic relationship between simap-rdfs-schema.ttl and Noria ontology
- https://github.com/Huawei-IOAM/yang2rdf - IETF yang to rdf ABox (data) tool
- https://gitlab.eurecom.fr/huawei/yang2rdf - yang to owl TBox (schema) tool utilising KG-Morph/RMLMapper

---

## Table of Contents

1. [Running the TBox Converter](#running-the-tbox-converter)
2. [Project Overview](#project-overview)
3. [Service Architecture: an 802.1ad S-VLAN to the BNG](#service-architecture-an-8021ad-s-vlan-to-the-bng)
4. [Q-in-Q VLAN Stitching](#q-in-q-vlan-stitching)
5. [yang4owl.py — Generic YANG to OWL Conversion](#yang4owlpy--generic-yang-to-owl-conversion)
6. [The Traversal Problem: Direct YANG→OWL vs YANG](#the-traversal-problem-direct-yangowl-vs-yang)
7. [Semantic Extensions to Enable Traversal](#semantic-extensions-to-enable-traversal)
8. [RDF-star: Annotated Shortcut Triples](#rdf-star-annotated-shortcut-triples)
9. [OWL + Semantics vs YANG for AI and Grounding](#owl--semantics-vs-yang-for-ai-and-grounding)
10. [Repository Structure](#repository-structure)
11. [Usage](#usage)
12. [SPARQL Query Examples](#sparql-query-examples)
13. [Prefix Reference](#prefix-reference)

---

## Project Overview

This project converts a set of IETF YANG data models describing a broadband fibre access network into an OWL 2 ontology and an enriched RDF instance graph. The modelled network spans physical fibre infrastructure (cables, enclosures, ODFs, racks) and L2 network topology (nodes, termination points and links with their VLAN tagging).

The target use case is a residential broadband network where ONTs connect via PON to OLTs, and the subscriber's traffic is delivered to a BNG as an IEEE 802.1ad (Q-in-Q) S-VLAN: the ONT sends C-VLAN 100, the OLT pushes S-VLAN 1000, a Switch bridges the S-VLAN and the BNG terminates it. The service is described entirely with the RFC 8345 / RFC 8944 L2 topology (tags and tag types on termination points, links between them) and tied to the physical fibre through the termination points' inventory mapping, enabling cross-layer SPARQL queries such as: *"which physical cables carry S-VLAN 1000?"*

A secondary engineering challenge is enabling **efficient graph traversal** from any ONT upstream to its ODF endpoint through the passive fibre plant, with full cable-by-cable path detail. Standard YANG-to-OWL conversion leaves this traversal impossible with a single SPARQL property path expression. This project documents that problem, the semantic solution, and why the resulting enriched knowledge graph outperforms raw YANG as a data substrate for AI reasoning and network intelligence applications.

---

## Service Architecture: an 802.1ad S-VLAN to the BNG

The broadband service is not an L2VPN: it is an IEEE 802.1ad S-VLAN delivered to the BNG, which RFC 8944 (`ietf-l2-topology`) describes directly on the RFC 8345 topology. No VPN service model is involved (the RFC 9291 / RFC 8466 L2VPN models are archived, see [Generate the TBox](#generate-the-tbox)).

```
┌─────────────────────────────────────────────────────────────────────┐
│  Layer 2 — L2 Network Topology                                      │
│  RFC 8345 (ietf-network / ietf-network-topology)                    │
│    nodes, termination points, links (source / destination)          │
│  RFC 8944 (ietf-l2-topology) + IEEE 802.1Q types                    │
│    TP attributes: encapsulation-type (vlan / qinq), outer-/inner-   │
│    tag, outer-/inner-tpid (c-vlan 0x8100 / s-vlan 0x88a8)           │
│  S-VLAN 1000 path:  OLT uplink ──► Switch p1 … Switch p24 ──► BNG   │
│  ietf-network-inventory-topology: TP port-ref → physical port       │
│                    port-ref = cable end ne-ref ↓                    │
├─────────────────────────────────────────────────────────────────────┤
│  Layer 1 — Physical Infrastructure                                  │
│  ietf-nwi-passive-inventory  •  ietf-network-inventory              │
│  ietf-ni-location  •  ietf-hardware                                 │
│  cab:optical-cable  •  cab:hasAEnd / cab:hasZEnd                    │
│  Racks, locations, ODF, ATB, enclosures, fibre cables               │
└─────────────────────────────────────────────────────────────────────┘
```

### What each layer answers

| Layer | Answers the question |
|---|---|
| Layer 1 — Physical | Where is the wire? What cable connects which enclosure? |
| Layer 2 — L2 Topology | Which port does it connect to? Which VLANs (and tag types) are on that port? Which links carry the S-VLAN? |

With both layers in one OWL graph, a single SPARQL query traverses from the S-VLAN's termination points to the physical cables carrying it. Should the service later be sold as an L2VPN, the attachment-circuit models (RFC 9833–9836: `ietf-ac-common`, `ietf-ac-svc`, `ietf-ac-ntw`, `ietf-ac-glue`) describe the S-VLAN access as an attachment circuit bound to an RFC 8466 / RFC 9291 VPN service.

### RFC 8944 augments RFC 8345

The relationship between RFC 8345 and RFC 8944 is itself an example of the YANG `augment` mechanism: RFC 8944 (`ietf-l2-topology`) augments RFC 8345's `termination-point` node to add L2-specific attributes. In the generated TBox, nodes created by this augmentation carry `rdfs:isDefinedBy` and `prov:wasAttributedTo` triples pointing to the `ietf-l2-topology` module — provenance tracking introduced in v4.7.35.

### Termination point to cable: inventory mapping

`ietf-network-inventory-topology` augments each termination point with `inventory-mapping-attributes`, whose `port-ref` names the physical port (`require-instance false`: the port need not be in the inventory). The fibre cable ends name the same port with `ne-ref`, so a termination point joins its cable by equality:

```turtle
ex:TP_OLT_Uplink nw-tp:hasInventoryMappingAttributes ex:TP_OLT_Uplink_Inventory .
ex:TP_OLT_Uplink_Inventory a nw-tp:inventory-mapping-attributes ;
    ex:port-ref inv-ne:OLT_MF2_1_nt1_uplink_1 .

cab:Cable_OLT_Switch_1 cab:hasAEnd cab:Cable_OLT_Switch_1_EndA .
cab:Cable_OLT_Switch_1_EndA ex:ne-ref inv-ne:OLT_MF2_1_nt1_uplink_1 .
```

---

## Q-in-Q VLAN Stitching

The broadband architecture uses IEEE 802.1ad Q-in-Q double tagging to carry customer VLANs (C-TAGs) inside an operator S-VLAN (S-TAG) to the BNG. The OLT is the translation point.

```
ONT            OLT PON port      OLT Uplink       Switch        BNG
│ C-TAG:100 │──────────────────►│ S-TAG:1000 │──────────────►│ S-TAG:1000 │
                                  C-TAG:100                    C-TAG:100
                                  (Q-in-Q)                     (terminated)
```

- **ONT UNI** — sends traffic tagged with C-VLAN 100 (customer VLAN, 802.1Q, TPID 0x8100)
- **OLT PON port** — receives the C-VLAN 100 frame
- **OLT uplink** — pushes S-VLAN 1000 (802.1ad, TPID 0x88a8) on top, forwarding a double-tagged frame to the Switch
- **Switch** — bridges on the outer S-VLAN 1000; the inner C-VLAN is carried transparently
- **BNG** — terminates S-VLAN 1000; S-TAG 1000 + C-TAG 100 identify the subscriber (PPPoE/IPoE above)

### How Q-in-Q is modelled in the graph

Each termination point carries the RFC 8944 L2 attributes: `encapsulation-type` (`l2tId:vlan` for single-tagged, `l2tId:qinq` for 802.1ad), the tags, and their tag types (`dot1qId:c-vlan` / `dot1qId:s-vlan`, the IEEE 802.1Q identities):

```turtle
ex:TP_OLT_Uplink_L2_Attributes a nw-tp:l2-termination-point-attributes ;
    ex:encapsulation-type l2tId:qinq ;
    ex:outer-tag "1000" ;           # S-TAG pushed by OLT
    ex:outer-tpid dot1qId:s-vlan ;
    ex:inner-tag "100" ;            # C-TAG preserved inside
    ex:inner-tpid dot1qId:c-vlan .
```

The links of the L2 access network (RFC 8345 `link` with `source` / `destination`) give the path: ONT UNI → OLT PON (C-VLAN 100 over the PON), OLT uplink → Switch port 1 and Switch port 24 → BNG (S-VLAN 1000).

---

## yang4owl.py — Generic YANG to OWL Conversion

`yang4owl.py` is a general-purpose YANG-to-OWL converter that takes a layered YANG repository (`--yang-root`, with `--layer` / `--only` to choose what is converted) or any flat directory of IETF YANG module files (`--yang-dir`) and produces a fully structured OWL 2 TBox in Turtle/RDF format, along with a companion SHACL shapes file for validation. Generated files are written to `output/` by default. See [Running the TBox Converter](#running-the-tbox-converter).

### How It Works

The converter uses [pyang](https://github.com/mbj4668/pyang) to parse and resolve YANG module dependencies, then walks the parsed abstract syntax tree through a multi-pass pipeline:

| Step | Description |
|------|-------------|
| 1 | Load the selected YANG modules (a whole directory, a layer selection, or one module plus its imports), resolving imports and includes |
| 2 | Initialise type resolvers, leafref resolvers, grouping resolvers, and context trackers |
| 3 | Register per-module namespaces as OWL ontology prefixes |
| 4 | Process YANG `grouping` definitions as OWL abstract classes |
| 5 | Walk the data model tree: modules, containers, lists, leaves, leaf-lists |
| 6 | Process `identity` hierarchies as OWL class hierarchies (each identity becomes both an `owl:Class` and a named individual — OWL 2 punning) |
| 7 | Process `augment` statements with full `uses` expansion; stamp new nodes with `rdfs:isDefinedBy` and `prov:wasAttributedTo` pointing to the augmenting module |
| 8 | Generate container-to-container `owl:ObjectProperty` links |
| 9 | Process imported module bases |
| 10 | Generate SHACL shapes for `typedef` constraints |
| 11 | Process `enumeration` types as OWL named individuals |
| 12 | Resolve pending `leafref` targets (Pass 2, after all classes exist) |
| 13 | Apply custom TBox patches (explicit `ObjectProperty` for cable-to-device links) |
| 14 | Add RDF-star shortcut properties for upstream connectivity |

### YANG Construct Mappings

| YANG Construct | OWL Output |
|----------------|------------|
| `container` | `owl:Class` with path-based URI; parent `owl:ObjectProperty` |
| `list` | `owl:Class` (list entry); key leaves become `owl:DatatypeProperty`; SHACL requires each key and checks key uniqueness among the entries of one parent (YANG keys are per parent); `owl:hasKey` only on top-level lists, since it is global |
| `leaf` (scalar type) | `owl:DatatypeProperty` with mapped `xsd:` range |
| `leaf` (leafref) | `owl:ObjectProperty` with resolved range class (Pass 2) |
| `leaf` (identityref) | `owl:ObjectProperty` with identity class as range |
| `typedef` | Resolved to base XSD type; SHACL shape for constraints |
| `identity` | `owl:Class` + `owl:NamedIndividual` (OWL 2 punning); base identity becomes `rdfs:subClassOf` |
| `grouping` | Abstract `owl:Class`; inlined at each `uses` site |
| `augment` | Properties added to target class; new nodes stamped with `rdfs:isDefinedBy` and `prov:wasAttributedTo` pointing to the augmenting module URI |
| `choice` / `case` | Disjoint `owl:Class` set under parent |
| `union` type | OWL subclass hierarchy |
| `enumeration` | Set of `owl:NamedIndividual` instances |
| `rpc` / `notification` | `owl:Class` with the YANG description, provenance (`prov:wasDerivedFrom`, `rdfs:isDefinedBy`) and the names of its top-level payload nodes (`ex:yangPayload`); payload leaves are not converted to properties |
| XSD constraints (`range`, `pattern`, `length`) | SHACL `sh:NodeShape` / `sh:PropertyShape` |
| `must` / `when` (on nodes, `augment`, `case`) | SHACL `sh:sparql` constraint where the XPath is translatable, else an `ex:yangMust` / `ex:yangWhen` annotation (see Notes) |

YANG to OWL/RDF Processing Map

| YANG Construct | OWL/RDF Treatment | Reasoning Category | Domain (rdfs:domain) | Range (rdfs:range) |
| :--- | :--- | :--- | :--- | :--- |
| container | owl:Class | Class Logic | N/A | N/A |
| list | owl:Class | Class Logic | N/A | N/A |
| leaf (Standard) | owl:DatatypeProperty | Data Assertions | Parent Class URI | XSD Type (e.g., xsd:boolean) |
| leaf (identityref) | owl:ObjectProperty | Semantic Relationship | Parent Class URI | Base Identity Class URI |
| leaf (leafref) | owl:ObjectProperty | Semantic Relationship | Parent Class URI | Target Class URI |
| leaf (union) | owl:ObjectProperty | Logic Profile Compatibility | Parent Class URI | Created Union Parent Class |
| leaf (instance-id) | owl:ObjectProperty | Meta-referencing | Parent Class URI | N/A (Tagged with metadata) |
| identity | owl:Class & NamedIndividual | Individual Punning | N/A | N/A |
| identity (base) | rdfs:subClassOf | Transitive Hierarchy | Specific Identity URI | Base Identity URI |
| grouping | Abstract owl:Class | Template Modeling | N/A | N/A |
| uses | Nested Grouping Resolution | Schema Flattening | Target Class URI | Resolved Property Range |
| choice/case | Structural Flattening | Query Optimisation | Parent Container URI | Resolved Property Range |
| typedef | sh:NodeShape | Constraint Validation | N/A | N/A |
| enum (Definition) | owl:Class & Named Individual | Categorical Hierarchy | N/A | N/A |
| rpc | owl:Class | Functional Modelling | N/A | N/A |
| notification | owl:Class | Functional Modelling | N/A | N/A |
| must/when | `sh:sparql` constraint (translatable XPath) or `ex:yangMust`/`ex:yangWhen` annotation | Conditional Logic | Parent class NodeShape (leaf) / class NodeShape (container) | N/A (SHACL SPARQL) |
| augment | Property injection + provenance | Monolithic integration | Augmented Target Class | Injected Node Class Type |
| Child Containment | has[ChildName] (ObjectProperty) | Structural Integrity | Parent Class URI | Child Class URI |

1. YANG Construct Address Mapping

The script performs a structural mapping of YANG primitives into equivalent OWL/RDF counterparts while ensuring semantic integrity.

* `container` and `list` Statements: These are translated into `owl:Class` definitions. The script creates a hierarchical class structure reflecting the nested nature of the original YANG tree.

* `leaf` and `leaf-list` Statements: Mapping is based on the data type. Standard types (string, boolean, decimal) become `owl:DatatypeProperty`. Boolean literals are optimized as bare `true` or `false` values for native interpretation by Stardog as `xsd:boolean`.

* `leafref` Statements: Recognized as relational keys and converted into `owl:ObjectProperty`, enabling native graph traversal between instances.

* `identity` and `identityref` Mapping Logic:

* Identities as Classes: Every YANG `identity` is primarily mapped as an `owl:Class`. If an identity has a `base` statement, the script creates an `rdfs:subClassOf` relationship.

* Identities as Individuals: Identities are also instantiated as `owl:NamedIndividual` of their respective classes to support value-based assignment in `identityref` leaves.

* `identityref` Conversion: When a leaf is of type `identityref`, the script generates an `owl:ObjectProperty` rather than a string. The `rdfs:range` is set to the `owl:Class` corresponding to the `base` identity.

* `choice` and `case` Statements: Treated as logical branches, generating disjoint classes to adhere to the exclusive nature of a YANG choice.

* `grouping` and `uses` Statements: Function as reusable templates. The script performs "NESTED GROUPING RESOLUTION" and "GROUPING EXPANSION WITH REFINE" to ensure the TBox reflects the final applied configuration.

* `augment` Statements: Handled by extending the target schema and resolving all cross-file dependencies through the following mechanisms:

  * **Target Path Resolution:** Identifies the absolute target path across module boundaries and resolves dependencies to locate the specific OWL class representing the target.

  * **Logical Property Injection:** Injects new nodes as properties of the target class. Sub-containers/lists become new classes linked via `owl:ObjectProperty`; leaves are added as `owl:DatatypeProperty` or `owl:ObjectProperty` with the target class as their domain.

  * **Monolithic Integration:** Processes all augmented modules in a single run to correctly map URIs to the augmenting module's namespace and expand any groupings within the augment block.

  * **Augment Provenance (v4.7.35+):** Every OWL class and property created by an `augment` statement is stamped with `rdfs:isDefinedBy` and `prov:wasAttributedTo` pointing to the augmenting module's URI. This enables queries such as *"which classes were contributed by ietf-l2-topology augmenting into ietf-network?"* — critical for understanding cross-RFC boundary contributions in multi-layer models.

  * **SHACL Extension:** Any constraints in the augmentation (e.g., `mandatory true`) are added as new SHACL shapes targeting the extended properties.

### OWL 2 Punning for Identity Resolution

A key design decision is the use of **OWL 2 punning** to represent YANG `identity` statements. Each identity such as `internal-cable`, `drop-cable`, or `ODF` is simultaneously:

- An `owl:Class` — so instances can be typed with `rdf:type`
- An `owl:NamedIndividual` — so it can be the *value* of an `owl:ObjectProperty`

A YANG `base` is expressed in both views: `rdfs:subClassOf <base>` for the class, and `rdf:type <base>` for the individual. The individual view is what an `identityref` value needs: its SHACL shape requires `sh:class <base>`, and queries such as `?role a nwiPassId:cable-role` match it. For example, `nwiPassId:access` is `rdfs:subClassOf` and `rdf:type` `nwiPassId:cable-role`.

This dual representation mirrors how YANG identities are used: as both a type taxonomy and as enumerated values on `identityref` leaves. It also applies to the L2 service identities: RFC 8944 encapsulation types such as `l2tId:vlan` and `l2tId:qinq`, and the IEEE 802.1Q tag types `dot1qId:c-vlan` and `dot1qId:s-vlan`, which are the values of the S-VLAN termination points' `encapsulation-type` and `outer-tpid` / `inner-tpid` leaves.

### Namespace Prefix Handling (v4.7.35+)

YANG models generate deeply hierarchical URIs (e.g. `http://www.huawei.com/ontology/ietf-network/networks/network/node/termination-point/`). Turtle serialisation requires a registered prefix for every URI namespace — otherwise `rdflib` falls back to full `<IRI>` notation in the output.

The converter uses a two-stage approach:

1. **Curated prefix list** — `_bind_ontology_prefixes()` registers ~230 human-readable named prefixes covering all known paths across the loaded YANG modules.
2. **Auto-bind fallback** — `_autobind_missing_prefixes()` scans every URI in both graphs after the curated pass and automatically registers any namespace still uncovered, deriving a compact prefix name from the path segments. This guarantees zero full IRIs in the serialised output regardless of which modules are loaded or how they augment each other.

### Provenance Tracking

Every generated OWL property carries a `prov:wasDerivedFrom` annotation recording the exact YANG XPath path that produced it, for example:

```turtle
ex:cable-role a owl:ObjectProperty ;
    prov:wasDerivedFrom "nwi-passive:cable-role?leaf" .
```

Augmented nodes additionally carry:

```turtle
niLocRack:rack-location a owl:Class ;
    rdfs:isDefinedBy  modu:ietf-ni-location ;
    prov:wasAttributedTo modu:ietf-ni-location .
```

---

## The Traversal Problem: Direct YANG→OWL vs YANG

### Traversal in Native YANG

In a native YANG data model, device connectivity is navigated by following `leafref` XPath expressions. A cable instance carries an `a-end` container and a `z-end` container; each end container contains a `ne-ref` leaf that is a `leafref` pointing to a network element's `ne-id` key leaf, or a `device-ref` leaf pointing to a passive device's identifier.

```yang
// ietf-nwi-passive-inventory.yang (simplified)
container cable {
  container a-end {
    leaf ne-ref {
      type leafref {
        path "/nwi:network-inventory/nwi:network-elements"
           + "/nwi:network-element/nwi:ne-id";
      }
    }
  }
  container z-end {
    leaf ne-ref { ... }
  }
}
```

A YANG client traversing from an ONT to its ODF would:

1. Read the ONT's `ne-id`
2. Find cables whose `z-end/ne-ref` matches that value
3. Read the cable's `a-end/ne-ref`
4. Look up the device at that identifier
5. Repeat steps 2–4 until reaching a device of type `ODF`

This works at the protocol level (NETCONF/RESTCONF) where the server enforces referential integrity, but it requires **application-layer traversal logic** — a procedural loop that resolves one hop at a time by matching string keys.

### Why Direct YANG→OWL Breaks Graph Traversal

When a YANG model is converted to OWL using a naïve or standard approach, `leafref` leaves become `owl:DatatypeProperty` assertions carrying **string literal values** — the referenced entity's key. For example:

```turtle
# What a naïve YANG→OWL converter produces:
inv-cab:cable_311_z-end  ex:ne-ref  "ONT_6" .
inv-cab:cable_311_a-end  ex:ne-ref  "ATB_71" .
```

This representation has a critical structural flaw: the string `"ONT_6"` is a literal, not a URI. **An RDF graph engine cannot follow a string literal to another node.** SPARQL property paths — the mechanism that enables `?start ex:someProperty+ ?end` transitive traversal — only traverse `owl:ObjectProperty` links between named resources (IRIs). They do not match on string equality across separate triples.

The traversal from ONT to ODF therefore requires **four intermediate hops per cable segment**:

```
?device
  → (z-end node via cab:hasZEnd)
    → (ne-ref literal string)
      → [string-match join to find the matching device IRI]
        → (next cable's z-end ne-ref string)
          ...
```

In SPARQL, expressing even two hops requires a `UNION` of explicit join patterns. For a real OSP network where an ONT may be 7 or more cable hops from its ODF, the query becomes combinatorially verbose and practically unmaintainable:

```sparql
# The kind of query required WITHOUT semantic enrichment (4-hop pattern per cable):
SELECT ?ont ?odf WHERE {
  ?ont a nwiNEs:network-element .
  ?zend1 ex:ne-ref ?ontId .
  ?ont ex:ne-id ?ontId .
  ?cable1 cab:hasZEnd ?zend1 .
  ?cable1 cab:hasAEnd ?aend1 .
  ?aend1 ex:device-ref ?dev1 .
  # ... repeat for every subsequent hop ...
  ?devN ex:device-type nwiPassId:ODF .
}
```

This query cannot be expressed with SPARQL `+` or `*` property path operators because there is no single property connecting `?device` to `?nextDevice` — the connection is mediated by four intermediate nodes and a string equality join.

**By contrast, the equivalent traversal in native YANG is also procedural** — it requires a loop of NETCONF `get` operations with XPath filters to resolve each `leafref` hop. Neither representation gives you a single declarative expression for arbitrary-depth traversal. The difference is that YANG is *designed* for this procedural access pattern, whereas OWL/RDF's power lies in property path reasoning — which the direct conversion completely fails to unlock.

---

## Semantic Extensions to Enable Traversal

To bridge the gap between the YANG data model structure and the graph traversal capabilities of OWL/SPARQL, `yang4owl.py` applies two layers of semantic enrichment beyond what standard YANG→OWL conversion produces.

### Layer 1: TBox Patch - Explicit ObjectProperties for Cable Terminations

The first layer replaces or supplements the string-valued `leafref` data properties with proper `owl:ObjectProperty` definitions. Three properties are defined that link cable end-point nodes directly to device IRIs:

```turtle
ex:device-ref  a owl:ObjectProperty ;
    rdfs:label  "device-ref" ;
    rdfs:comment "Reference to a passive device (e.g. ATB or Enclosure)." ;
    rdfs:domain  cab:a-end, cab:z-end, cabChild:a-end, cabChild:z-end ;
    rdfs:range   nwi:passive-device .

ex:ne-ref  a owl:ObjectProperty ;
    rdfs:domain  cab:a-end, cab:z-end, cabChild:a-end, cabChild:z-end ;
    rdfs:range   nwiNEs:network-element .

ex:component-ref  a owl:ObjectProperty ;
    rdfs:range   nwiComps:component .
```

In the generated TBox, a property with several domains like these gets one generated superclass as its domain (`ex:ne-ref rdfs:domain sharedDomain:ne-ref`, with `cab:a-end rdfs:subClassOf sharedDomain:ne-ref` and so on), because several `rdfs:domain` values would mean their intersection; see "Shared leaf properties" under [Notes and known limitations](#notes-and-known-limitations).

With these definitions in the TBox and corresponding IRI-valued triples in the ABox, a graph engine can now traverse from a cable end-point to the actual device resource. However, the path from device to device still requires traversing through: `cable → z-end → device` and `cable → a-end → next-device`, which is still a multi-hop property chain — not a single step.

### Layer 2: Materialised Shortcut Properties

The second and decisive layer introduces **direct device-to-device shortcut properties** that collapse the entire 4-hop cable traversal path into a single `owl:ObjectProperty` link:

```turtle
# TBox declarations (Step 14)
ex:hasUpstreamDevice  a owl:ObjectProperty ;
    rdfs:label   "has upstream device" ;
    rdfs:comment "Materialised shortcut: device at Z-end of a cable → device at A-end (upstream).
                  Annotated via RDF-star with ex:viaCable and ex:cableRole.
                  Enables: ?device ex:hasUpstreamDevice+ ?odf ." .

ex:hasDownstreamDevice  a owl:ObjectProperty ;
    owl:inverseOf  ex:hasUpstreamDevice ;
    rdfs:label     "has downstream device" .
```

These properties exist in the TBox as semantic declarations.

The ABox data for every cable `nwi:cable` individual resolves the Z-end and A-end device references and includes:

```turtle
# Direct shortcut triple (added to the base graph):
inv-ne:ONT_6   ex:hasUpstreamDevice   inv-dev:ATB_71 .
inv-dev:ATB_71 ex:hasDownstreamDevice inv-ne:ONT_6 .
```

The result: a traversal query that once required a bounded `UNION` of multiple explicit hop patterns now collapses to:

```sparql
SELECT ?ont ?odf WHERE {
  ?ont a nwiNEs:network-element .
  ?ont ex:hasUpstreamDevice+ ?odf .
  ?odf ex:device-type nwiPassId:ODF .
}
```

### Cable Role Priority (TBox Semantics)

The cable hierarchy in the OSP domain is ordered by network tier. Each cable role identity carries an `ex:rolePriority` integer annotation defined in the TBox:

```turtle
nwiPassId:internal-cable     ex:rolePriority  0 .
nwiPassId:drop-cable         ex:rolePriority  1 .
nwiPassId:access-cable       ex:rolePriority  2 .
nwiPassId:branch-cable       ex:rolePriority  3 .
nwiPassId:aggregation-cable  ex:rolePriority  4 .
nwiPassId:distribution-cable ex:rolePriority  5 .
nwiPassId:trunk-cable        ex:rolePriority  6 .
```

This is a deliberate architectural decision: `ex:rolePriority` is a **definitional** property of the YANG identity term (a schema-level fact about what each cable tier means), not an empirical measurement of a network instance. It belongs in the TBox. Queries that need to order path hops by network tier must therefore join both named graphs:

```sparql
FROM <ietf:abox>
FROM <ietf:tbox>
```

### Other Optimisations

**A. Structural Flattening (Choice/Case Removal)**

The script removes `case` statements as intermediate classes, attaching properties directly to the parent container instance. This reduces the number of "hops" required for graph traversal, significantly increasing query performance.

**B. Enhanced Identity Management**

Utilizes URI-based identity mapping instead of string matching. For instance, a port's type is mapped directly to an IRI (e.g., `<.../nwiPassId/active-device>`). This supports multi-level discovery via hierarchical inference; a query for "all physical network elements" will return all sub-classes defined from IANA hardware identities.

**C. SHACL Isolation and Validation**

Because OWL uses an "open-world" assumption, the script isolates strict YANG "closed-world" constraints into a separate SHACL graph. This allows Stardog's Integrity Constraint Validation (ICV) engine to enforce rules without polluting the logical consistency of the ontology.

**D. Cable and Fiber Path Optimisation**

Specialized logic flattens cable and fiber representations, mapping reified structures like `cable -> a-end -> device-type` into clear logical endpoints. This enables the use of native URI references (`ex:device-ref`) and port-level linkages (`ex:port-ref`) to ensure unbroken path traces.

**E. Hardware Hierarchy and State Management**

Maintains deep hardware hierarchies (Chassis → Module → Port) using `ex:parent` references. Operational states are separated by reified state containers (`hwcomp:hasState`) allowing complex reasoning, such as finding all ports affected by a specific chassis failure.

---

## RDF-star: Annotated Shortcut Triples

### The Problem with Plain Shortcuts

Materialising `ex:hasUpstreamDevice` shortcut triples gives us efficient traversal, but loses the cable context for each hop. Knowing that `ONT_6 → ATB_71` is useful, but network engineers and AI systems also need to know *which cable* connects them, its *role/tier*, and optionally its *physical length*. In standard RDF, attaching metadata to a triple requires reification (verbosely creating a proxy resource), which is cumbersome to query.

### RDF-star Solution

This project uses **RDF-star** (RDF 1.2 / Turtle\* syntax) to attach cable context directly to each shortcut triple as a **statement-level annotation**. The `ABoxConnectivityEnricher` emits the following pattern for every upstream hop:

```turtle
# Base shortcut triple:
inv-ne:ONT_6  ex:hasUpstreamDevice  inv-dev:ATB_71 .

# RDF-star annotation block (Turtle* syntax):
<<inv-ne:ONT_6  ex:hasUpstreamDevice  inv-dev:ATB_71>>
    ex:viaCable   inv-cab:cable_311 ;
    ex:cableRole  nwiPassId:internal-cable .
```

The `<<subject predicate object>>` notation in Turtle\* treats the triple itself as a subject, allowing additional properties to be asserted *about* the triple. The two annotation properties are defined in the TBox:

```turtle
ex:viaCable   a owl:ObjectProperty ;
    rdfs:comment "RDF-star annotation on ex:hasUpstreamDevice:
                  the physical cable realising this hop." .

ex:cableRole  a owl:ObjectProperty ;
    rdfs:comment "RDF-star annotation on ex:hasUpstreamDevice:
                  role/tier of the cable." .
```

### Querying RDF-star Annotations

In SPARQL\* (supported by Stardog and other RDF-star-capable stores), the annotation can be queried inline using the same `<<...>>` syntax:

```sparql
PREFIX inv-ne:    <http://www.huawei.com/instances/network-element/>
PREFIX ex:        <http://www.huawei.com/ontology/>

SELECT ?from ?to ?cable ?role ?priority ?length
FROM <ietf:topology:abox>
FROM <ietf:topology:tbox>
WHERE {
    inv-ne:ONT_6 ex:hasUpstreamDevice* ?from .
    ?from ex:hasUpstreamDevice ?to .
    << ?from ex:hasUpstreamDevice ?to >> ex:viaCable   ?cable .
    << ?from ex:hasUpstreamDevice ?to >> ex:cableRole  ?role .
    ?role ex:rolePriority ?priority .
    OPTIONAL { ?cable ex:length ?length . }
}
ORDER BY ?priority
```

This returns the full annotated hop-by-hop path from ONT_6 to its ODF, with cable IRI, role, tier priority, and physical length per hop — all in a single query, with no application-layer looping.

### Why Not Standard RDF Reification?

Standard RDF reification (using `rdf:Statement`, `rdf:subject`, `rdf:predicate`, `rdf:object`) achieves the same goal but requires four extra triples per annotated statement and produces queries that are verbose, harder to read, and significantly slower to execute in most triple stores. RDF-star is natively supported by Stardog and stores that implement the RDF 1.2 specification, producing cleaner syntax with equivalent expressiveness and better query performance.

### Output File Format

The enriched ABox is written as a **Turtle\*** file with the `.ttls` extension. Stardog automatically detects the Turtle\* parser from this extension. The file is a valid superset of standard Turtle — the base triples are standard RDF; only the `<<...>>` annotation blocks require an RDF-star-capable parser.

---

## OWL + Semantics vs YANG for AI and Grounding

### The Core Question

Both YANG and the enriched OWL graph represent the same underlying network reality. The question is which representation is more *useful* as a data substrate when AI systems — large language models, retrieval-augmented generation pipelines, graph neural networks, or automated reasoning engines — need to understand, query, or reason about the network.

### YANG Limitations for AI

YANG is an excellent **configuration and operational data schema language**, but it presents significant difficulties for AI consumption:

**Structural opacity.** A YANG model is a schema, not data. The actual network state lives in NETCONF `get` responses or YANG instance data files — a separate format that requires understanding the schema to interpret. An AI system must hold both the schema and the data in context simultaneously to answer questions about the network.

**Procedural traversal requirement.** As shown in the traversal problem section, navigating relationships in YANG data requires procedural loops that resolve `leafref` pointers one step at a time. There is no mechanism for expressing "find all ONTs that cannot reach an ODF" as a single declarative statement. AI systems are poor at executing procedural database traversal logic reliably.

**No native semantics.** YANG defines structure and constraints, but not meaning. It has no concept of `owl:inverseOf`, transitivity, disjointness, or class hierarchy inference. A `device-type` leaf with value `ODF` is just a string to a YANG parser; there is no mechanism to assert that ODF is a subtype of passive-device without augmenting the model.

**Opaque identity system.** YANG `identity` and `identityref` provide a lightweight taxonomy, but the hierarchy is not traversable as a graph. An AI cannot naturally ask "which device types are passive equipment?" without understanding the module's `identity` tree and writing code to walk it.

**Schema volatility.** YANG models evolve with IETF drafts. Each new version may restructure paths, rename leaves, or change leafref targets. Any AI system that has learned the schema structure must be retrained or re-prompted when the schema changes.

**No cross-layer linking.** In YANG, the physical inventory (ietf-nwi-passive-inventory) and the L2 topology (ietf-l2-topology, RFC 8944) are separate datastores accessed via separate NETCONF sessions (as would be any service models layered on top). Answering "which physical cables carry S-VLAN 1000?" requires orchestrating several protocol sessions with custom join logic.

### OWL + Semantic Enrichment Advantages

The enriched OWL knowledge graph addresses each of these limitations directly.

**Self-describing data.** In RDF, every triple is a complete, self-contained statement with globally unique IRIs as subjects and predicates. An AI system reading `inv-ne:ONT_6 ex:hasUpstreamDevice inv-dev:ATB_71` understands the full relationship without needing a separate schema. The ontology TBox provides additional context (`rdfs:label`, `rdfs:comment`, `rdfs:domain`, `rdfs:range`) that an LLM can use directly.

**Declarative traversal.** The materialised `ex:hasUpstreamDevice+` property path enables a single SPARQL query to answer questions like "which ONTs have no path to an ODF?", "what is the total cable length from ONT_6 to its ODF?", and "which ONTs share a trunk cable?" — all without application-layer logic. This aligns with how AI systems are best used: generating declarative queries, not procedural algorithms.

**Explicit semantics.** The TBox expresses machine-interpretable facts: `ex:hasDownstreamDevice owl:inverseOf ex:hasUpstreamDevice` means a reasoning engine can infer downstream links from upstream links without them being explicitly stored. Disjoint class declarations, domain/range constraints, and cardinality restrictions allow automatic consistency checking and inference that YANG cannot express.

**Grounded identity.** Cable roles, device types, equipment classes, and L2 encapsulation and tag types are OWL named individuals with stable IRIs and `rdfs:label`/`rdfs:comment` annotations. An LLM grounded on the TBox understands that `l2tId:qinq` is 802.1ad double tagging, that `dot1qId:s-vlan` is the outer (operator) tag type, and that `nwiPassId:trunk-cable` is the highest-tier cable in the hierarchy (`ex:rolePriority 6`).

**Cross-layer federation in a single graph.** Because the physical and topology layers are loaded into the same OWL graph and linked via the termination points' `port-ref`, `ex:ne-ref`, and `cab:hasAEnd/hasZEnd`, a single SPARQL query can span them. No separate protocol sessions or join orchestration required.

**Context-preserving edges (RDF-star).** The RDF-star annotation pattern means that every `ex:hasUpstreamDevice` link carries its full provenance — which cable, which role, what tier. An AI asked "why is ONT_6 classified as a drop-cable customer?" can retrieve the annotated path and reason over both the topology and the semantic properties of each hop. YANG has no equivalent construct for annotating individual data relationships with metadata.

**Natural language alignment.** OWL ontologies, with their `rdfs:label` and `rdfs:comment` annotations, are far closer to natural language than YANG models. An LLM generating SPARQL from a user question like "show me all customers without a working path to a distribution point" can map directly from the question's vocabulary to ontology terms.

**Federated reasoning.** OWL graphs can be merged with other knowledge graphs (geospatial data, fault management ontologies, SLA definitions) using shared IRIs as join keys. A unified graph can then answer cross-domain questions — e.g., "which ONTs in fault zone Z have a path length exceeding 5km?" — that would require orchestrating multiple separate YANG datastores with custom join logic.

### Comparative Summary

| Capability | YANG | OWL + RDF-star |
|---|---|---|
| Schema definition | ✅ Excellent | ✅ Good (TBox) |
| Instance data | ✅ NETCONF / instance data | ✅ ABox triples |
| Traversal expression | ❌ Procedural loop | ✅ Single SPARQL property path |
| Semantic inference | ❌ None | ✅ OWL reasoner / SPARQL |
| Edge metadata | ❌ Not supported | ✅ RDF-star annotations |
| AI/LLM readability | ⚠️ Requires schema + data together | ✅ Self-describing triples |
| Grounded identity | ⚠️ Identity hierarchy only | ✅ Named individuals + labels |
| Cross-layer service modelling | ❌ Separate datastores per RFC | ✅ Single graph, TP `port-ref` = cable end `ne-ref` |
| Cross-domain federation | ❌ Protocol-level only | ✅ IRI-based graph merge |
| Consistency checking | ⚠️ YANG `must` / `when` only | ✅ OWL + SHACL |
| Query language | XPath (schema), RESTCONF (data) | SPARQL 1.1 / SPARQL* |
| Standard body | IETF RFC 7950 | W3C OWL 2, RDF 1.2 |

### Verdict

For **AI grounding and automated reasoning**, the enriched OWL knowledge graph is significantly more capable than native YANG. The combination of materialised shortcut properties, RDF-star edge annotations, OWL 2 semantics, a well-labelled TBox, and cross-layer provenance links gives AI systems everything they need to reason declaratively over a complete network: a traversable graph, self-describing terms, semantic constraints, and rich edge metadata spanning from the customer's S-VLAN service down to physical cable. YANG remains the authoritative source-of-truth protocol schema for device management; OWL is the superior representation for intelligence and reasoning over the data that schema describes.

---

## Repository Structure

```
Network-Ontology-Knowledge-Graphs/
├── LICENSE                      # MIT
├── yang4owl.py                  # TBox converter + ABox enricher (v4.7.35)
├── requirements.txt             # Python dependencies (pyang, rdflib)
├── yang/                        # YANG sources by layer (see Running the TBox Converter)
├── yang-ivy-tree/               # pyang tree output for the inventory/topology modules (reference)
├── data-sets/                   # ABox instance data (real network build)
│   ├── ietf-data.ttls           # Main ABox, RDF-star (Turtle-star)
│   ├── layer2_network_service.ttls  # 802.1ad S-VLAN service: RFC 8345 / RFC 8944 L2 topology data
│   ├── chassis-instance-data.ttl
│   ├── rack-row-data.ttl
│   └── power-energy-data.ttl
├── output/                      # Generated by yang4owl.py (default --output-dir)
│   ├── ietf-model-python2.{ttl,shacl,html}                  # Combined TBox (all layers) / SHACL / parse tree
│   ├── ietf-network-topology@2018-02-26-python2.{ttl,shacl}, ….html  # RFC 8345 topology only
│   ├── ietf-simap-topology-04-python2.{ttl,shacl}, ….html   # SIMAP core topology (draft -04)
│   ├── ietf-simap-features-01-python2.{ttl,shacl}, ….html   # SIMAP additional features (draft -01)
│   ├── ietf-simap-python2.{ttl,shacl}, ietf-simap.html    # SIMAP topology + features combined
│   └── simap-ontology-python.ttl  # SIMAP topology TBox (same content as ietf-simap-topology-04-python2.ttl)
├── ietf124-simap-rdfs-schema.ttl  # IETF 124 hackathon RDFS schema (from yang2rdf, not generated by yang4owl.py)
├── eurecom/yang2rdf/mapping/    # yang2rdf (KG-Morph) mapping reference
└── README.md
```

> `.ttls` files use RDF-star and require an RDF-star capable parser (Stardog, Jena, RDF4J); plain `rdflib` cannot load `ietf-data.ttls`.

---

## Usage

### 1. Generate the TBox

Install the dependencies and generate the TBox as described in [Running the TBox Converter](#running-the-tbox-converter). In short (`--base-uri` must match the namespace used in your ABox; the committed data uses `http://www.huawei.com/ontology`):

```bash
python3 yang4owl.py --yang-root yang --layer all \
    --base-uri <ontology-namespace> --output <name>.ttl [--html <name>.html] [--output-dir output] [--raw]
```

### 2. Load TBox

Load the TBox into a named graph referred to as `ietf:tbox`.

### 3. Load the ABox

Load the ABox instance data into a named graph referred to as `ietf:abox`. The ABox covers both populated layers:
- **Layer 1:** Physical cables, enclosures, racks (`cab:optical-cable`, `nwi:passive-device`)
- **Layer 2:** The L2 access network: nodes, termination points with L2 attributes and inventory mapping, and links (`net:node`, `nw-node:termination-point`, `nw-tp:l2-termination-point-attributes`, `net:link`)

### Loading into Stardog Cloud Free

It is recommended to load the TBox and ABox data into different named graphs. When defining the Stardog database, enable edge properties (RDF*) to support RDF-star queries.

```bash
stardog data add --named-graph ietf:tbox mydb output/ietf-model-python2.ttl
stardog data add --named-graph ietf:abox mydb data-sets/ietf-data.ttls
```

> **Note:** Queries using `ex:rolePriority` must include `FROM <ietf:tbox>` in addition to `FROM <ietf:abox>`, as priority values are defined in the TBox.

---

## SPARQL Query Examples

### ONT_6 with its connected enclosures, cables, cable role, cable priority

```sparql
PREFIX inv-ne: <http://www.huawei.com/instances/network-element/>
PREFIX ex: <http://www.huawei.com/ontology/>

SELECT ?from ?to ?cable ?role ?priority
FROM <ietf:abox>
FROM <ietf:tbox>
WHERE {
  inv-ne:ONT_6 ex:hasUpstreamDevice* ?from .
  ?from ex:hasUpstreamDevice ?to .
  << ?from ex:hasUpstreamDevice ?to >> ex:viaCable ?cable .
  << ?from ex:hasUpstreamDevice ?to >> ex:cableRole ?role .
  ?role ex:rolePriority ?priority .
}
ORDER BY ?priority
```

```csv
from,to,cable,role,priority
http://www.huawei.com/instances/network-element/ONT_6,http://www.huawei.com/instances/passive-device/ATB_71,http://www.huawei.com/instances/cable/cable_311,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/internal-cable,0
http://www.huawei.com/instances/passive-device/ATB_71,http://www.huawei.com/instances/passive-device/enclosure_33,http://www.huawei.com/instances/cable/cable_316,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/drop-cable,1
http://www.huawei.com/instances/passive-device/enclosure_33,http://www.huawei.com/instances/passive-device/enclosure_39,http://www.huawei.com/instances/cable/cable_30,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/access-cable,2
http://www.huawei.com/instances/passive-device/enclosure_39,http://www.huawei.com/instances/passive-device/enclosure_56,http://www.huawei.com/instances/cable/cable_53,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/branch-cable,3
http://www.huawei.com/instances/passive-device/enclosure_56,http://www.huawei.com/instances/passive-device/enclosure_65,http://www.huawei.com/instances/cable/cable_337,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/aggregation-cable,4
http://www.huawei.com/instances/passive-device/enclosure_75,http://www.huawei.com/instances/passive-device/ODF_1,http://www.huawei.com/instances/cable/cable_417,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/distribution-cable,5
http://www.huawei.com/instances/passive-device/enclosure_65,http://www.huawei.com/instances/passive-device/enclosure_75,http://www.huawei.com/instances/cable/cable_133,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/distribution-cable,5
```

### All ONTs with a path to an ODF

```sparql
PREFIX ex:        <http://www.huawei.com/ontology/>
PREFIX nwiNEs:    <http://www.huawei.com/ontology/ietf-network-inventory/network-inventory/network-elements/>
PREFIX nwiPassId: <http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/>

SELECT ?ont ?odf
FROM <ietf:topology:abox>
FROM <ietf:topology:tbox>
WHERE {
    ?ont  a nwiNEs:network-element .
    ?ont ex:ne-id ?ontId .
    FILTER(CONTAINS(STR(?ontId), "ONT"))
    ?ont  ex:hasUpstreamDevice+  ?odf .
    ?odf  ex:device-type  nwiPassId:ODF .
}
```

```csv
ont,odf
http://www.huawei.com/instances/network-element/ONT_2,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_4,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_6,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_8,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_9,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_11,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_13,http://www.huawei.com/instances/passive-device/ODF_1
http://www.huawei.com/instances/network-element/ONT_14,http://www.huawei.com/instances/passive-device/ODF_1
```

### Annotated hop-by-hop path for a single ONT

```sparql
PREFIX inv-ne:    <http://www.huawei.com/instances/network-element/>
PREFIX ex:        <http://www.huawei.com/ontology/>

SELECT ?from ?to ?cable ?role ?priority ?length
FROM <ietf:topology:abox>
FROM <ietf:topology:tbox>
WHERE {
    inv-ne:ONT_6 ex:hasUpstreamDevice* ?from .
    ?from ex:hasUpstreamDevice ?to .
    << ?from ex:hasUpstreamDevice ?to >> ex:viaCable   ?cable .
    << ?from ex:hasUpstreamDevice ?to >> ex:cableRole  ?role .
    ?role ex:rolePriority ?priority .
    OPTIONAL { ?cable ex:length ?length . }
}
ORDER BY ?priority
```

```csv
from,to,cable,length,role,priority
http://www.huawei.com/instances/network-element/ONT_6,http://www.huawei.com/instances/passive-device/ATB_71,http://www.huawei.com/instances/cable/cable_311,,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/internal-cable,0
http://www.huawei.com/instances/passive-device/ATB_71,http://www.huawei.com/instances/passive-device/enclosure_33,http://www.huawei.com/instances/cable/cable_316,55,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/drop-cable,1
http://www.huawei.com/instances/passive-device/enclosure_33,http://www.huawei.com/instances/passive-device/enclosure_39,http://www.huawei.com/instances/cable/cable_30,37,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/access-cable,2
http://www.huawei.com/instances/passive-device/enclosure_39,http://www.huawei.com/instances/passive-device/enclosure_56,http://www.huawei.com/instances/cable/cable_53,100,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/branch-cable,3
http://www.huawei.com/instances/passive-device/enclosure_56,http://www.huawei.com/instances/passive-device/enclosure_65,http://www.huawei.com/instances/cable/cable_337,130,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/aggregation-cable,4
http://www.huawei.com/instances/passive-device/enclosure_75,http://www.huawei.com/instances/passive-device/ODF_1,http://www.huawei.com/instances/cable/cable_417,1558,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/distribution-cable,5
http://www.huawei.com/instances/passive-device/enclosure_65,http://www.huawei.com/instances/passive-device/enclosure_75,http://www.huawei.com/instances/cable/cable_133,984,http://www.huawei.com/ontology/identity/ietf-nwi-passive-inventory/distribution-cable,5
```

### Total path length for ONT_6

```sparql
PREFIX inv-ne: <http://www.huawei.com/instances/network-element/>
PREFIX ex: <http://www.huawei.com/ontology/>

SELECT ?ont (SUM(COALESCE(?length,0)) AS ?totalMetres) (COUNT(?cable) AS ?hops)
FROM <ietf:topology:abox>
FROM <ietf:topology:tbox>
WHERE {
  BIND(inv-ne:ONT_6 AS ?ont)
  ?ont ex:hasUpstreamDevice* ?from .
  ?from ex:hasUpstreamDevice ?to .
  << ?from ex:hasUpstreamDevice ?to >> ex:viaCable ?cable .
  << ?from ex:hasUpstreamDevice ?to >> ex:cableRole ?role .
  OPTIONAL { ?cable ex:length ?length . }
}
GROUP BY ?ont
```

```csv
ont,totalMetres,hops
http://www.huawei.com/instances/network-element/ONT_6,2864,7
```

### ONT_6 cable path and length to ODF

```sparql
PREFIX inv-ne:   <http://www.huawei.com/instances/network-element/>
PREFIX ex:       <http://www.huawei.com/ontology/>

SELECT ?from ?to ?cable ?length ?cleanRole ?priority
FROM <ietf:topology:abox>
FROM <ietf:topology:tbox>
WHERE {
  inv-ne:ONT_6 ex:hasUpstreamDevice* ?from .
  ?from ex:hasUpstreamDevice ?to .
  << ?from ex:hasUpstreamDevice ?to >> ex:viaCable  ?cable .
  << ?from ex:hasUpstreamDevice ?to >> ex:cableRole ?rawRole .
  BIND(REPLACE(STR(?rawRole), "^.*[:/#]", "") AS ?cleanRole)
  VALUES (?targetRole ?priority) {
      ("internal-cable" 1)
      ("drop-cable" 2)
      ("access-cable" 3)
      ("branch-cable" 4)
      ("aggregation-cable" 5)
      ("distribution-cable" 6)
  }
  FILTER(?cleanRole = ?targetRole)
  OPTIONAL { ?cable ex:length ?length . }
}
ORDER BY ?priority
```

```csv
from,to,cable,length,cleanRole,priority
http://www.huawei.com/instances/network-element/ONT_6,http://www.huawei.com/instances/passive-device/ATB_71,http://www.huawei.com/instances/cable/cable_311,,internal-cable,1
http://www.huawei.com/instances/passive-device/ATB_71,http://www.huawei.com/instances/passive-device/enclosure_33,http://www.huawei.com/instances/cable/cable_316,55,drop-cable,2
http://www.huawei.com/instances/passive-device/enclosure_33,http://www.huawei.com/instances/passive-device/enclosure_39,http://www.huawei.com/instances/cable/cable_30,37,access-cable,3
http://www.huawei.com/instances/passive-device/enclosure_39,http://www.huawei.com/instances/passive-device/enclosure_56,http://www.huawei.com/instances/cable/cable_53,100,branch-cable,4
http://www.huawei.com/instances/passive-device/enclosure_56,http://www.huawei.com/instances/passive-device/enclosure_65,http://www.huawei.com/instances/cable/cable_337,130,aggregation-cable,5
http://www.huawei.com/instances/passive-device/enclosure_75,http://www.huawei.com/instances/passive-device/ODF_1,http://www.huawei.com/instances/cable/cable_417,1558,distribution-cable,6
http://www.huawei.com/instances/passive-device/enclosure_65,http://www.huawei.com/instances/passive-device/enclosure_75,http://www.huawei.com/instances/cable/cable_133,984,distribution-cable,6
```

### All ONT upstream hops and cable length

```sparql
PREFIX inv-ne:    <http://www.huawei.com/instances/network-element/>
PREFIX ex:        <http://www.huawei.com/ontology/>

SELECT ?ont ?ontId (SUM(COALESCE(?length,0)) AS ?totalMetres) (COUNT(?cable) AS ?hops)
FROM <ietf:topology:abox>
FROM <ietf:topology:tbox>
WHERE {
  {
    SELECT ?ont ?ontId
    WHERE {
      ?ont ex:ne-id ?ontId .
      FILTER(CONTAINS(STR(?ontId), "ONT"))
    }
  }
  ?ont ex:hasUpstreamDevice* ?from .
  ?from ex:hasUpstreamDevice ?to .
  << ?from ex:hasUpstreamDevice ?to >> ex:viaCable  ?cable .
  << ?from ex:hasUpstreamDevice ?to >> ex:cableRole ?role .
  OPTIONAL { ?cable ex:length ?length . }
}
GROUP BY ?ont ?ontId
ORDER BY ?ontId
```

```csv
ont,ontId,totalMetres,hops
http://www.huawei.com/instances/network-element/ONT_1,ONT_1,283,6
http://www.huawei.com/instances/network-element/ONT_10,ONT_10,283,6
http://www.huawei.com/instances/network-element/ONT_11,ONT_11,2846,7
http://www.huawei.com/instances/network-element/ONT_12,ONT_12,980,5
http://www.huawei.com/instances/network-element/ONT_13,ONT_13,2839,7
http://www.huawei.com/instances/network-element/ONT_14,ONT_14,2872,7
http://www.huawei.com/instances/network-element/ONT_15,ONT_15,0,1
http://www.huawei.com/instances/network-element/ONT_16,ONT_16,0,1
http://www.huawei.com/instances/network-element/ONT_17,ONT_17,0,1
http://www.huawei.com/instances/network-element/ONT_18,ONT_18,0,1
http://www.huawei.com/instances/network-element/ONT_2,ONT_2,2830,7
http://www.huawei.com/instances/network-element/ONT_3,ONT_3,0,1
http://www.huawei.com/instances/network-element/ONT_4,ONT_4,2843,7
http://www.huawei.com/instances/network-element/ONT_5,ONT_5,283,6
http://www.huawei.com/instances/network-element/ONT_6,ONT_6,2864,7
http://www.huawei.com/instances/network-element/ONT_7,ONT_7,283,6
http://www.huawei.com/instances/network-element/ONT_8,ONT_8,2854,7
http://www.huawei.com/instances/network-element/ONT_9,ONT_9,2851,7
```

### Which ports carry S-VLAN 1000, and with which C-VLAN? (802.1ad termination points)

```sparql
PREFIX ex:      <http://www.huawei.com/ontology/>
PREFIX nw-node: <http://www.huawei.com/ontology/ietf-network/networks/network/node/>
PREFIX nw-tp:   <http://www.huawei.com/ontology/ietf-network/networks/network/node/termination-point/>
PREFIX l2tId:   <http://www.huawei.com/ontology/identity/ietf-l2-topology/>
PREFIX dot1qId: <http://www.huawei.com/ontology/identity/ieee802-dot1q-types/>

SELECT ?nodeId ?tpId ?sTag ?cTag
FROM <ietf:abox>
FROM <ietf:tbox>
WHERE {
    ?node ex:node-id ?nodeId ;
          nw-node:hasTerminationPoint ?tp .
    ?tp ex:tp-id ?tpId ;
        nw-tp:hasL2TerminationPointAttributes ?l2 .
    ?l2 ex:encapsulation-type l2tId:qinq ;
        ex:outer-tpid dot1qId:s-vlan ;
        ex:outer-tag ?sTag .
    OPTIONAL { ?l2 ex:inner-tag ?cTag }
}
```

```csv
nodeId,tpId,sTag,cTag
olt,nt1_uplink_1,1000,100
switch,port_1,1000,
switch,port_24,1000,
bng,port_1,1000,100
```

### Which physical cables carry S-VLAN 1000? (cross-layer: Layer 2 → Layer 1)

Each S-VLAN link's source termination point names its physical port (`port-ref`); the cable whose end has the same `ne-ref` carries the link.

```sparql
PREFIX ex:      <http://www.huawei.com/ontology/>
PREFIX net:     <http://www.huawei.com/ontology/ietf-network/networks/network/>
PREFIX netLink: <http://www.huawei.com/ontology/ietf-network/networks/network/link/>
PREFIX nw-tp:   <http://www.huawei.com/ontology/ietf-network/networks/network/node/termination-point/>
PREFIX dot1qId: <http://www.huawei.com/ontology/identity/ieee802-dot1q-types/>
PREFIX cab:     <http://www.huawei.com/ontology/ietf-network-inventory/network-inventory/cable/>

SELECT ?linkId ?srcTp ?dstTp ?cable
FROM <ietf:abox>
FROM <ietf:tbox>
WHERE {
    ?link a net:link ;
          ex:link-id ?linkId ;
          netLink:hasSource / ex:source-tp ?src ;
          netLink:hasDestination / ex:dest-tp ?dst .
    ?src ex:tp-id ?srcTp ;
         nw-tp:hasL2TerminationPointAttributes [ ex:outer-tpid dot1qId:s-vlan ; ex:outer-tag "1000" ] ;
         nw-tp:hasInventoryMappingAttributes / ex:port-ref ?port .
    ?dst ex:tp-id ?dstTp ;
         nw-tp:hasL2TerminationPointAttributes [ ex:outer-tpid dot1qId:s-vlan ; ex:outer-tag "1000" ] .
    ?cable cab:hasAEnd | cab:hasZEnd ?end .
    ?end ex:ne-ref ?port .
}
```

```csv
linkId,srcTp,dstTp,cable
link-olt-switch-svlan1000,nt1_uplink_1,port_1,http://www.huawei.com/ontology/ietf-network-inventory/network-inventory/cable/Cable_OLT_Switch_1
link-switch-bng-svlan1000,port_24,port_1,http://www.huawei.com/ontology/ietf-network-inventory/network-inventory/cable/Cable_Switch_BNG_1
```

### Where does the customer C-VLAN enter the S-VLAN? (802.1ad tag push)

A node with a single-tagged (802.1Q) termination point and a double-tagged (802.1ad) one whose inner tag is that C-VLAN pushes the S-TAG.

```sparql
PREFIX ex:      <http://www.huawei.com/ontology/>
PREFIX nw-node: <http://www.huawei.com/ontology/ietf-network/networks/network/node/>
PREFIX nw-tp:   <http://www.huawei.com/ontology/ietf-network/networks/network/node/termination-point/>
PREFIX l2tId:   <http://www.huawei.com/ontology/identity/ietf-l2-topology/>

SELECT ?nodeId ?customerTp ?cTag ?uplinkTp ?sTag
FROM <ietf:abox>
FROM <ietf:tbox>
WHERE {
    ?node ex:node-id ?nodeId ;
          nw-node:hasTerminationPoint ?c , ?s .
    ?c ex:tp-id ?customerTp ;
       nw-tp:hasL2TerminationPointAttributes [ ex:encapsulation-type l2tId:vlan ; ex:outer-tag ?cTag ] .
    ?s ex:tp-id ?uplinkTp ;
       nw-tp:hasL2TerminationPointAttributes [ ex:encapsulation-type l2tId:qinq ; ex:outer-tag ?sTag ; ex:inner-tag ?cTag ] .
}
```

```csv
nodeId,customerTp,cTag,uplinkTp,sTag
olt,lt1_pon_1,100,nt1_uplink_1,1000
```

---

## Prefix Reference

### Base

| Prefix | Namespace URI | Description |
|---|---|---|
| `ex:` | `http://www.huawei.com/ontology/` | Base ontology namespace |
| `inv-ne:` | `http://www.huawei.com/instances/network-element/` | NE instance data |
| `inv-dev:` | `http://www.huawei.com/instances/passive-device/` | Passive device instances |
| `inv-cab:` | `http://www.huawei.com/instances/cable/` | Cable instances |

### Layer 1 — Physical Inventory

| Prefix | Namespace URI | Source |
|---|---|---|
| `cab:` | `.../ietf-network-inventory/network-inventory/cable/` | ietf-nwi-passive-inventory |
| `nwi:` | `.../ietf-network-inventory/network-inventory/` | ietf-network-inventory |
| `nwiNEs:` | `.../network-inventory/network-elements/network-element/` | ietf-network-inventory |
| `nwiComp:` | `.../network-element/components/component/` | ietf-network-inventory |
| `nwiPassId:` | `.../identity/ietf-nwi-passive-inventory/` | ietf-nwi-passive-inventory |
| `ianaHw:` | `.../identity/iana-hardware/` | iana-hardware |
| `niLocRacks:` | `.../network-inventory/locations/racks/` | ietf-ni-location |
| `niLocRack:` | `.../network-inventory/locations/racks/rack/` | ietf-ni-location |
| `niLocLoc:` | `.../network-inventory/locations/location/` | ietf-ni-location |

### Layer 2 — Network Topology (RFC 8345 + RFC 8944)

| Prefix | Namespace URI | Source RFC |
|---|---|---|
| `nw-node:` | `.../ietf-network/networks/network/node/` | RFC 8345 |
| `net:` | `.../ietf-network/networks/network/` | RFC 8345 |
| `netLink:` / `nw-link:` | `.../ietf-network/networks/network/link/` | RFC 8345 |
| `nw-tp:` | `.../ietf-network/networks/network/node/termination-point/` | RFC 8345 (L2 attributes from RFC 8944) |
| `nw-s-tp:` | `.../ietf-network-state/networks/network/node/termination-point/` | RFC 8345 state tree (`-state` modules) |
| `nw-s-node:` | `.../ietf-network-state/networks/network/node/` | RFC 8345 state tree (`-state` modules) |
| `grpL2t:` | `.../grouping/ietf-l2-topology/` | RFC 8944 |
| `l2tId:` | `.../identity/ietf-l2-topology/` | RFC 8944 (`eth-encapsulation-type`: `ethernet`, `vlan`, `qinq`) |
| `dot1qId:` | `.../identity/ieee802-dot1q-types/` | IEEE 802.1Q tag types (`c-vlan`, `s-vlan`) |

### Key Identity Values

| Identity | Prefix | Meaning |
|---|---|---|
| `l2tId:qinq` | RFC 8944 | 802.1ad double-tagged termination point (`encapsulation-type`) |
| `l2tId:vlan` | RFC 8944 | 802.1Q single-tagged termination point (`encapsulation-type`) |
| `dot1qId:s-vlan` | IEEE 802.1Q | S-TAG type, TPID 0x88a8 (`outer-tpid`) |
| `dot1qId:c-vlan` | IEEE 802.1Q | C-TAG type, TPID 0x8100 (`outer-tpid` / `inner-tpid`) |
| `nwiPassId:ODF` | ietf-nwi-passive | Optical Distribution Frame device type |
| `nwiPassId:aggregation-cable` | ietf-nwi-passive (overlay) | Cable tier 4 — OLT to Switch |
| `nwiPassId:trunk-cable` | ietf-nwi-passive (overlay) | Cable tier 6 — Switch to BNG |

The `*-cable` roles (`internal`, `drop`, `access`, `branch`, `aggregation`, `distribution`, `trunk`) are declared by the pragmatics overlay as `cable-role` identities, each `rdfs:subClassOf` the matching YANG identity where one exists (e.g. `access-cable` → `access`); YANG has no `drop` or `internal` role. Fibre types use the YANG identities (`nwiPassId:G652D`, `nwiPassId:G657A2`).
