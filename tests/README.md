# yang4owl conformance tests

Checks that the YANG → OWL/SHACL conversion and the ABox stay correct. The converter runs once per
session into a temporary directory (nothing is written to `output/`), producing the five committed outputs. The archived models (`yang/*/archive/`) are converted too (`archived` fixture), from a temporary root, because they exercise converter features the active models don't.

```bash
source venv/bin/activate && pip install -r requirements-dev.txt
python -m pytest tests                 # everything (about a minute)
python -m pytest tests -k "not behaviour and not readme"   # quicker structural checks
```

| File | What it guards |
|---|---|
| `test_yang_sources.py` | every import resolves, file name = module name, no module in two folders, layering rule, pyang has no errors, hand-corrected modules keep their header |
| `test_reproducibility.py` | committed `output/*.ttl` / `*.shacl` are reproduced (compared as RDF graphs), SIMAP copy matches, combined SIMAP = union of the two SIMAP TBoxes, committed prefix declarations reproduced, auto prefixes independent of the hash seed, kind-qualified (`ieeeDoTyGrp`) and path-qualified on collision (`networkStateDestination`), never numbered, README "Current outputs" counts, clean conversion log |
| `test_tbox_integrity.py` | no undefined refs (partial TBoxes: only the 3 inventory classes the overlay links to), no Object+Datatype properties, one domain/range per property (generated superclasses), one unit, declared annotation terms, identities typed with their base, cable roles, deprecation / state flags on shared properties, augments in the right tree with provenance, no global `owl:hasKey` on nested lists, described notifications |
| `test_yang_to_tbox.py` | against pyang: identities, every data node, scalar ranges = resolved YANG types, leafref targets, state flags = effective config, a shape per typedef, mandatory containers and choices = an independent RFC 7950 walk (on the ontology's models and the archived VPN models) |
| `test_shacl_integrity.py` | per-class property shapes without conflicts, anchored patterns, no dangling refs, no invalid must/when triples, all must/when translated, SPARQL parses and names existing terms, key shapes use real properties, per-parent key uniqueness, every NodeShape loads in pyshacl |
| `test_shacl_behaviour.py` | typedef unions/enums/patterns, identityref values, per-class datatypes and units, list keys, targeted must/when cases (the VPN ones on the archived models), and a generic check of every single-EXISTS must/when constraint |
| `test_xpath_translator.py` | `XPathToSparql`: must behaviour on the synthetic `xpath-test.yang` (XPath 1.0 grammar, core functions, YANG 1.1 functions; a passing and a failing value each), lexer disambiguation, unit tests against a fake schema, unsupported constructs raise |
| `test_abox_conformance.py` | ABox uses only declared terms, values match property kinds, identityref values valid, must/when and key uniqueness hold, the layer-2 data fully conforms |
| `test_layers.py` | each `--layer 1`..`4` run: clean log, same layer≤N modules as combined, no higher-layer terms, no undefined refs, terms/subclass axioms a subset of combined, SHACL refs resolve and load, ABox must/when and keys hold, layer-2 data conforms; the top layer reproduces the `--layer all` graphs |
| `test_readme.py` | README SPARQL examples give their documented results (run with pyoxigraph; "All ONT upstream hops" is an expected failure, since it needs Stardog's join of two `<< >>` patterns) |
| `test_rfc7950_types.py` | RFC 7950 type restrictions on the synthetic `facets-test.yang`: typedef-chain ranges/lengths with `min`/`max` and several intervals, `invert-match`, `decimal64` fraction-digits, `bits` (incl. YANG 1.1 restriction), `binary` octet length, union members; `YangFacets` unit tests |
| `test_rfc7950_structure.py` | RFC 7950 data-node semantics on the synthetic `structure-test.yang`: `unique`, list min/max-elements, choice (mandatory, one case, shorthand and augment-added cases), case-conditional mandatory leaves, mandatory non-presence containers, refine on descendant paths, `augment`/`when` inside `uses`, `require-instance false`, mandatory leafref |
| `test_rfc7950_features.py` | features / `if-feature` under several `--features` sets (data nodes, identities, enums, refine, feature depending on a feature) and deviations (`not-supported` inline / in a uses / in a case, `replace` type, `add` mandatory / max-elements / unique, `delete` units; target converted alone is untouched) on synthetic fixtures |
| `test_rfc7950_misc.py` | on the synthetic `misc-test.yang` + submodule `misc-sub.yang`: defaults (own, typedef-inherited, enum, identity, leaf-list, choice default case), ordered-by, anydata/anyxml, module-level leaf-list/anyxml/uses/choice, action and nested notification, submodule ownership, extensions, module metadata, bit positions, error-message/error-app-tag, import revision-date mismatch |
| `test_archive.py` | `yang/*/archive/`: archived modules stay out of the ontology, no active module imports one, and the archived VPN models still convert cleanly |
| `test_fixture_modules.py` | units inheritance and must comparisons on `fixtures/yang` |
| `test_lint.py` | pyflakes |

Synthetic modules for RFC 7950 constructs the real models don't use live in `fixtures/yang/layer1-fixtures/` (converted with `--only`, never part of the ontology); when the converter learns a new statement, add a fixture there and a test.

When a test fails after a deliberate model change, fix the converter or data, regenerate the outputs,
and update README counts; adjust a test only if the invariant it encodes no longer applies.
