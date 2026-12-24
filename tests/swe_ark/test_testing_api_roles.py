"""A public testing API and its protected specs can share a source directory."""

import pytest

from harbor.swe_ark.grader.similarity import build_filtered_tree_diff, is_test_file
from harbor.swe_ark.trinity_backend import (
    _decompose_product_only_tree,
    _testing_api_sources,
)

ENTRY = "src/testing/index.ts"
API = "src/testing/runner/index.ts"
HELPER = "src/testing/runner/options.ts"
SPEC = "src/testing/runner/test/options.spec.ts"
BASE = {
    ENTRY: b"export { create } from './runner/index';\n",
    API: b"import { options } from './options';\nexport function create() { return options(); }\n",
    HELPER: b"export function options() { return 1; }\n",
    SPEC: b"it('reads options', () => expect(options()).toBe(1));\n",
}
WITNESS = {
    **BASE,
    API: BASE[API].replace(b"return options()", b"return 2 * options()"),
    HELPER: BASE[HELPER].replace(b"return 1", b"return 2"),
}
OVERLAY = {"ops": [{"path": SPEC}], "protected_anchors": [{"path": SPEC}]}


def test_primary_product_keeps_implementation_and_restores_specs():
    sources = _testing_api_sources(BASE, WITNESS, OVERLAY)
    assert sources == {API, HELPER}
    assert all(is_test_file(path) for path in BASE)
    submitted = {**BASE, HELPER: BASE[HELPER].replace(b"1", b"3"), SPEC: b""}
    product, _ = _decompose_product_only_tree(
        start_files=BASE,
        start_modes={},
        submitted_files=submitted,
        submitted_modes={},
        testing_api=sources,
    )
    assert product[HELPER] == submitted[HELPER]
    assert product[SPEC] == BASE[SPEC]
    diff = build_filtered_tree_diff(BASE, submitted, testing_api=sources)
    assert HELPER in diff and SPEC not in diff
    assert build_filtered_tree_diff(BASE, submitted) == ""


@pytest.mark.parametrize("field", ["ops", "protected_anchors"])
def test_verifier_ownership_takes_precedence(field):
    overlay = {**OVERLAY, field: [*OVERLAY[field], {"path": HELPER}]}
    assert _testing_api_sources(BASE, WITNESS, overlay) == {API}
    assert not _testing_api_sources(BASE, WITNESS, {**OVERLAY, field: []})


def test_only_unchanged_public_entry_and_real_calls_can_establish_role():
    assert not _testing_api_sources(BASE, BASE, OVERLAY)
    assert not _testing_api_sources(BASE, {**WITNESS, ENTRY: b""}, OVERLAY)
    for changed in (
        {API: WITNESS[API].replace(b"options()", b"3")},
        {HELPER: WITNESS[HELPER] + b"test('check', check);\n"},
        {HELPER: b"export function other() { return 2; }\n"},
    ):
        assert HELPER not in _testing_api_sources(BASE, WITNESS | changed, OVERLAY)


@pytest.mark.parametrize(
    "name", ["tests/case", "demo.test", "demo.spec", "fixtures/case"]
)
def test_reexports_do_not_grant_access_to_dedicated_test_files(name):
    path = f"src/testing/{name}.ts"
    base = {
        ENTRY: f"export {{ f }} from './{name}';\n".encode(),
        path: b"export function f() {}",
    }
    assert not _testing_api_sources(base, {**base, path: base[path] + b"\n"}, OVERLAY)
