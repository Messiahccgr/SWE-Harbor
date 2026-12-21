import pytest

from harbor.swe_ark.errors import BundleIntegrityError
from harbor.swe_ark.statement import public_statement


@pytest.mark.unit
def test_public_scope_legacy_and_order():
    raw = "Original brief.\n"
    assert public_statement(raw, {}, ()) == raw
    manifest = {
        "public_scope": {
            "writable": ["billing"],
            "protected": ["test suite"],
            "attachments": ["demo.csv"],
        }
    }
    result = public_statement(raw, manifest, ("demo.csv",))
    assert result.startswith(raw)
    assert (
        result.index("billing") < result.index("test suite") < result.index("demo.csv")
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides",
    [
        {"attachments": ["unlisted"]},
        {"protected": ["billing"]},
        {"writable": []},
        {"hidden": []},
        {"protected": "test suite"},
        {"writable": [{}]},
        {"attachments": ["demo.csv", "demo.csv"]},
    ],
)
def test_public_scope_requires_exact_approved_fields(overrides):
    scope = {"writable": ["billing"], "protected": [], "attachments": ["demo.csv"]}
    with pytest.raises(BundleIntegrityError):
        public_statement(
            "Brief", {"public_scope": {**scope, **overrides}}, ("demo.csv",)
        )
