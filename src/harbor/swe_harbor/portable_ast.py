"""Shared by the host and the standalone pytest probe. Standard library only."""

from __future__ import annotations

import ast


def portable_ast_dump(node: object) -> str:
    """Serialize AST content independently of Python's ast.dump empty-field defaults."""
    if isinstance(node, ast.AST):
        fields = (
            f"{name}={portable_ast_dump(value)}"
            for name, value in ast.iter_fields(node)
            if value is not None and not (isinstance(value, list) and not value)
        )
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return "[" + ", ".join(portable_ast_dump(value) for value in node) + "]"
    return repr(node)
