"""Render the approved public scope for both Harbor and the in-process agent port."""

from __future__ import annotations

import re
from typing import Any

from harbor.swe_ark.errors import BundleIntegrityError

_PRIVATE_INSTRUCTION_PATTERN = re.compile(
    r"(?i)("
    r"verifier/task_spec\.json|verifier/overlay|witness_tree\.json|/verifier/|"
    r"\btsk_[0-9a-f]{16,}\b|\bbnd_[0-9a-f]{16,}\b|\btrial_[0-9a-f]{16,}\b|"
    r"not\s+affected\s+by\s+this|branch\s+\S+\s+is\s+not\s+affected|"
    r"no\s+backport\s+needed|skip\s+backport|"
    r"不受影响|不适用|无需移植|不需要移植|未受影响"
    r")"
)


def verify_final_instruction(instruction: str) -> None:
    """Reject private verifier references and blind decision spoilers in the public prompt."""
    if _PRIVATE_INSTRUCTION_PATTERN.search(instruction):
        raise BundleIntegrityError(
            "Public instructions contain private verifier references or a decision spoiler",
            code="firewall_blocked_final_instruction",
        )


def public_statement(
    markdown: str,
    manifest: dict[str, Any],
    inputs: tuple[str, ...],
) -> str:
    if "public_scope" not in manifest:
        return markdown
    scope = manifest["public_scope"]
    labels = {
        "writable": "Writable scope",
        "protected": "Protected scope",
        "attachments": "Provided inputs",
    }
    if (
        not isinstance(scope, dict)
        or scope.keys() != labels.keys()
        or any(
            not isinstance(entries, list)
            or not all(
                isinstance(entry, str) and entry.strip() and "\x00" not in entry
                for entry in entries
            )
            or len(set(entries)) != len(entries)
            for entries in scope.values()
        )
        or not scope["writable"]
        or set(scope["writable"]).intersection(scope["protected"])
        or sorted(scope["attachments"]) != sorted(inputs)
    ):
        raise BundleIntegrityError(
            "Invalid public statement scope", code="invalid_public_scope"
        )
    sections = [markdown]
    for key, label in labels.items():
        if scope[key]:
            sections.append(
                f"## {label}\n\n" + "\n".join("- " + entry for entry in scope[key])
            )
    return "\n\n".join(sections)
