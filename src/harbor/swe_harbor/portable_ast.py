"""Shared by the host and the standalone pytest probe. Standard library only."""

from __future__ import annotations

import ast


def portable_ast_dump(node: object) -> str:
    """Serialize AST content independently of Python's ast.dump empty-field defaults."""
    # CPython 3.8 represented subscript indices with extra Index and ExtSlice
    # nodes. Serialize the same expressions as their modern counterparts.
    if isinstance(node, ast.AST) and type(node).__name__ == "Index":
        return portable_ast_dump(vars(node)["value"])
    if isinstance(node, ast.AST) and type(node).__name__ == "ExtSlice":
        return f"Tuple(elts={portable_ast_dump(vars(node)['dims'])}, ctx=Load())"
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


def unittest_classes(modules: dict[str, ast.Module]) -> dict[tuple[str, str], str]:
    """Find simple TestCase subclasses and their unambiguous local parent, if any."""
    roots: dict[tuple[str, str], str] = {}
    pending = {}
    for rel, mod in modules.items():
        imports = {}
        for stmt in mod.body:
            if not isinstance(stmt, ast.ImportFrom):
                continue
            for alias in stmt.names:
                name = alias.asname or alias.name
                if (
                    not stmt.level
                    and stmt.module == "unittest"
                    and alias.name == "TestCase"
                ):
                    imports[name] = ("unittest", "TestCase")
                elif (
                    stmt.level == 1
                    and stmt.module is not None
                    and stmt.module.isidentifier()
                ):
                    sibling = rel.rpartition("/")[0]
                    imports[name] = (
                        f"{sibling}/{stmt.module}.py"
                        if sibling
                        else f"{stmt.module}.py",
                        alias.name,
                    )
        for cls in mod.body:
            if not isinstance(cls, ast.ClassDef) or len(cls.bases) != 1:
                continue
            base = cls.bases[0]
            key = (rel, cls.name)
            if (
                isinstance(base, ast.Attribute)
                and isinstance(base.value, ast.Name)
                and base.value.id == "unittest"
                and base.attr == "TestCase"
            ):
                roots[key] = ""
            elif isinstance(base, ast.Name):
                parent = imports.get(base.id, (rel, base.id))
                if parent == ("unittest", "TestCase"):
                    roots[key] = ""
                else:
                    pending[key] = parent
    while pending:
        known = [child for child, parent in pending.items() if parent in roots]
        if not known:
            break
        for child in known:
            parent = pending.pop(child)
            roots[child] = parent[1] if child[0] == parent[0] else ""
    return roots


def inherited_unittest_methods(
    classes: dict[tuple[str, str], str], modules: dict[str, ast.Module]
) -> list[tuple[str, str, str, str]]:
    """Bind inherited test methods to their source declaration and respect overrides."""
    methods = {
        (rel, cls.name): {
            x.name
            for x in cls.body
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for rel, mod in modules.items()
        for cls in mod.body
        if isinstance(cls, ast.ClassDef)
    }
    inherited = []
    for (rel, child), parent in classes.items():
        seen = set(methods[rel, child])
        visited = {child}
        while parent and parent not in visited:
            visited.add(parent)
            for name in methods[rel, parent]:
                if name.startswith("test") and name not in seen:
                    inherited.append((rel, child, parent, name))
                seen.add(name)
            parent = classes[rel, parent]
    return inherited
