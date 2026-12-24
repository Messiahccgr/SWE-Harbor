"""Locked standalone replica of `dev2task.analysis.similarity.compare_diffs` + Git Myers tree diff & header-collision guard."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any

from rapidfuzz.fuzz import ratio

from harbor.swe_ark.bundle import validate_safe_bundle_relpath

TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b\d+(?:\.\d+)?\b|[A-Za-z_$][\w$]*|[^\s]'
)

LOCK_FILES = frozenset(
    {
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "Cargo.lock",
        "go.sum",
        "Gemfile.lock",
        "composer.lock",
        "pubspec.lock",
        "Package.resolved",
        "Manifest.toml",
        "renv.lock",
        "mix.lock",
        "rebar.lock",
        "packages.lock.json",
        "flake.lock",
        "cabal.project.freeze",
        "stack.yaml.lock",
        "Gopkg.lock",
        "glide.lock",
        "pixi.lock",
        "bun.lock",
        "bun.lockb",
    }
)

_TEST_DIR_SEGMENTS = frozenset(
    {
        "test",
        "tests",
        "__tests__",
        "spec",
        "specs",
        "e2e",
        "itest",
        "itests",
        "unittest",
        "unittests",
        "testing",
        "testdata",
        "fixtures",
        "__fixtures__",
        "__snapshots__",
        "expected",
    }
)


def line_tokens(line: str) -> list[str]:
    return [str(tok) for tok in TOKEN_RE.findall(line.strip())]


def is_irrelevant(path: str) -> bool:
    posix = PurePosixPath(path)
    name = posix.name.lower()
    stem = posix.stem.lower()
    lower = path.lower()
    return (
        posix.name in LOCK_FILES
        or any(
            word in name
            for word in (
                "changelog",
                "authors",
                "contributors",
                "release_notes",
                "release-notes",
                "releasenotes",
            )
        )
        or stem in {"history", "news"}
        or lower.startswith(
            (
                "news/",
                "changelog.d/",
                "changes/",
                ".changes/",
                "newsfragments/",
                ".changeset/",
            )
        )
        or "/newsfragments/" in lower
        or "/.changes/" in lower
        or name in {"version", "version.txt", "_version.py", ".mailmap"}
    )


def is_test_file(path: str) -> bool:
    if not path:
        return False
    posix = PurePosixPath(path)
    parts_lower = [p.lower() for p in posix.parts[:-1]]
    if any(seg in _TEST_DIR_SEGMENTS for seg in parts_lower):
        return True
    name = posix.name
    lower_name = name.lower()
    stem = posix.stem
    lower_stem = stem.lower()
    return (
        lower_name.startswith("test_")
        or lower_stem.endswith(
            ("_test", ".test", "_spec", ".spec", "_unittest", ".unittest")
        )
        or (len(stem) > 4 and stem.endswith(("Test", "Tests", "Spec", "Specs")))
        or lower_name.endswith((".snap", ".snapshot"))
    )


def _parse(patch: str) -> list[dict[str, Any]]:
    hunks: list[dict[str, Any]] = []
    path = ""
    current: dict[str, Any] | None = None
    ordinal = 0
    old_line = new_line = 0
    for line in patch.splitlines():
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
            continue
        if line.startswith(("--- ", "diff --git ")):
            continue
        if line.startswith("@@ "):
            match = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if match:
                old_line, new_line = map(int, match.groups())
            current = {
                "file": path,
                "lines": [],
                "ast": Counter(),
                "old_numbers": [],
                "new_numbers": [],
            }
            hunks.append(current)
            continue
        if line.startswith(" "):
            old_line += 1
            new_line += 1
            continue
        if line[:1] not in {"+", "-"}:
            continue
        if current is None:
            current = {
                "file": path,
                "lines": [],
                "ast": Counter(),
                "old_numbers": [],
                "new_numbers": [],
            }
            hunks.append(current)
        side = line[0]
        if side == "-":
            number = old_line
            old_line += 1
        else:
            number = new_line
            new_line += 1
        tokens = tuple(line_tokens(line[1:]))
        if tokens:
            current["old_numbers" if side == "-" else "new_numbers"].append(number)
            current["lines"].append(
                {"id": ordinal, "side": side, "tokens": tokens, "text": line[1:]}
            )
            ordinal += 1
    return [h for h in hunks if h["lines"]]


def _jaccard(a: Counter[Any], b: Counter[Any]) -> float:
    denominator = sum((a | b).values())
    return sum((a & b).values()) / denominator if denominator else 0.0


def _hunk_score(a: dict[str, Any], b: dict[str, Any]) -> float:
    tokens_a = Counter(
        (line["side"], token) for line in a["lines"] for token in line["tokens"]
    )
    tokens_b = Counter(
        (line["side"], token) for line in b["lines"] for token in line["tokens"]
    )
    intersection = sum((tokens_a & tokens_b).values())
    minimum = min(sum(tokens_a.values()), sum(tokens_b.values()))
    jac = _jaccard(tokens_a, tokens_b)
    token_score = max(jac, intersection / minimum) if minimum >= 2 else jac
    ast_score = _jaccard(a["ast"], b["ast"]) if a.get("ast") and b.get("ast") else 0.0
    return max(token_score, ast_score)


def _compare_hunks(
    ha: list[dict[str, Any]], hb: list[dict[str, Any]], *, threshold: float = 0.70
) -> dict[str, Any]:
    candidates = sorted(
        ((_hunk_score(a, b), i, j) for i, a in enumerate(ha) for j, b in enumerate(hb)),
        reverse=True,
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    best: dict[int, float] = {}
    for score, i, j in candidates:
        if score < threshold:
            continue
        a, b = ha[i], hb[j]
        pairs = []
        for x in a["lines"]:
            for y in b["lines"]:
                if x["side"] != y["side"]:
                    continue
                sim = ratio(" ".join(x["tokens"]), " ".join(y["tokens"])) / 100
                if sim >= threshold:
                    pairs.append((sim, x["id"], y["id"]))
        for sim, x_id, y_id in sorted(pairs, reverse=True):
            if x_id not in used_a and y_id not in used_b:
                used_a.add(x_id)
                used_b.add(y_id)
                best[i] = max(best.get(i, 0.0), score)
    size_a = sum(len(h["lines"]) for h in ha)
    size_b = sum(len(h["lines"]) for h in hb)
    exact_a = Counter((line["side"], line["tokens"]) for h in ha for line in h["lines"])
    exact_b = Counter((line["side"], line["tokens"]) for h in hb for line in h["lines"])
    equivalent = exact_a == exact_b and size_a > 0
    return {
        "relation": "equivalent" if equivalent else "similar",
        "coverage_a": len(used_a) / size_a if size_a else 0.0,
        "coverage_b": len(used_b) / size_b if size_b else 0.0,
        "matched_lines": len(used_a),
        "lines_a": size_a,
        "lines_b": size_b,
        "hunk_similarity": [best.get(i, 0.0) for i in range(len(ha))],
        "unmatched_hunks_a": [
            i
            for i, h in enumerate(ha)
            if any(line["id"] not in used_a for line in h["lines"])
        ],
        "unmatched_hunks_b": [
            i
            for i, h in enumerate(hb)
            if any(line["id"] not in used_b for line in h["lines"])
        ],
    }


def compare_diffs(a: str, b: str, *, threshold: float = 0.70) -> dict[str, Any]:
    """Exact field-for-field mirror of `dev2task.analysis.similarity.compare_diffs`."""
    ha, hb = _parse(a), _parse(b)
    result = _compare_hunks(ha, hb, threshold=threshold)
    identity = [
        [[line["side"], line["tokens"]] for h in hunks for line in h["lines"]]
        for hunks in (ha, hb)
    ]
    result["similarity_id"] = sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()[:24]
    return result


def count_raw_tokenized_hunk_lines(diff_text: str) -> tuple[int, bool]:
    if "GIT binary patch" in diff_text or "\nBinary files " in f"\n{diff_text}":
        return 0, True
    raw_count = 0
    has_collision = False
    rem_old = 0
    rem_new = 0
    for line in diff_text.splitlines():
        in_hunk = rem_old > 0 or rem_new > 0
        if not in_hunk and line.startswith("@@ "):
            parts = line.split(" ")
            if len(parts) >= 3:
                o_spec = parts[1].lstrip("-")
                n_spec = parts[2].lstrip("+")
                rem_old = int(o_spec.split(",")[1]) if "," in o_spec else 1
                rem_new = int(n_spec.split(",")[1]) if "," in n_spec else 1
            continue
        if in_hunk:
            if line.startswith("\\ No newline at end of file"):
                continue
            if line.startswith(("+++ ", "--- ", "@@ ", "diff --git ")):
                has_collision = True
            if line.startswith(" ") and rem_old > 0 and rem_new > 0:
                rem_old -= 1
                rem_new -= 1
            elif line.startswith("-") and rem_old > 0:
                rem_old -= 1
                if line_tokens(line[1:]):
                    raw_count += 1
            elif line.startswith("+") and rem_new > 0:
                rem_new -= 1
                if line_tokens(line[1:]):
                    raw_count += 1
    return raw_count, has_collision


def build_filtered_tree_diff(
    base_tree: dict[str, bytes],
    submitted_tree: dict[str, bytes],
    *,
    base_modes: dict[str, str] | None = None,
    submitted_modes: dict[str, str] | None = None,
    testing_api: frozenset[str] = frozenset(),
) -> str:
    filtered_base = {
        validate_safe_bundle_relpath(k, forbid_git=True): v
        for k, v in base_tree.items()
        if (not is_test_file(k) or k in testing_api) and not is_irrelevant(k)
    }
    filtered_sub = {
        validate_safe_bundle_relpath(k, forbid_git=True): v
        for k, v in submitted_tree.items()
        if (not is_test_file(k) or k in testing_api) and not is_irrelevant(k)
    }
    base_modes = base_modes or {}
    submitted_modes = submitted_modes or {}
    # With rename detection disabled unchanged entries have no effect on a
    # diff. Avoid copying whole repositories for each candidate comparison.
    changed = {
        path
        for path in filtered_base.keys() | filtered_sub.keys()
        if filtered_base.get(path) != filtered_sub.get(path)
        or base_modes.get(path, "100644") != submitted_modes.get(path, "100644")
    }
    if not changed:
        return ""

    for path in sorted(changed):
        ob = filtered_base.get(path)
        nb = filtered_sub.get(path)
        if ob == nb:
            continue
        for side_b in (ob, nb):
            if side_b is not None:
                if b"\x00" in side_b:
                    return f"Binary files a/{path} and b/{path} differ\n"
                try:
                    side_b.decode("utf-8")
                except UnicodeDecodeError:
                    return f"Binary files a/{path} and b/{path} differ\n"

    clean_env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "HOME": "/dev/null",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    with tempfile.TemporaryDirectory(prefix="hb_myers_diff_") as tmp:
        # Only literal, already sealed bytes enter Git's object store. Never
        # check paths out, or let ignore rules, attributes or filters select files.
        def git(*args: str, data: bytes = b"") -> bytes:
            return subprocess.run(
                ["git", *args],
                cwd=tmp,
                env=clean_env,
                input=data,
                capture_output=True,
                check=True,
            ).stdout

        git("init", "--bare", "-q")

        def write_tree(tree: dict[str, bytes], modes: dict[str, str]) -> str:
            git("read-tree", "--empty")
            paths = sorted(changed.intersection(tree))
            if paths:
                blobs = Path(tmp) / "payloads"
                blobs.mkdir(exist_ok=True)
                for n, rel in enumerate(paths):
                    (blobs / str(n)).write_bytes(tree[rel])
                ids = git(
                    "hash-object",
                    "-w",
                    "--no-filters",
                    "--stdin-paths",
                    data=b"".join(
                        f"payloads/{i}\n".encode() for i in range(len(paths))
                    ),
                ).splitlines()
                entries = bytearray()
                for rel, oid in zip(paths, ids, strict=True):
                    mode = modes.get(rel, "100644")
                    if mode not in {"100644", "100755", "120000"}:
                        raise ValueError(f"Invalid mode for {rel!r}")
                    entries.extend(
                        mode.encode() + b" " + oid + b"\t" + rel.encode() + b"\0"
                    )
                git("update-index", "-z", "--index-info", data=bytes(entries))
            return git("write-tree").decode().strip()

        left = write_tree(filtered_base, base_modes)
        right = write_tree(filtered_sub, submitted_modes)
        raw_diff = git(
            "diff",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--diff-algorithm=myers",
            "--no-indent-heuristic",
            "-U3",
            left,
            right,
            "--",
        ).decode("utf-8")

    out_lines: list[str] = []
    cur_old_path = ""
    rem_o = 0
    rem_n = 0
    for ln in raw_diff.splitlines():
        in_h = rem_o > 0 or rem_n > 0
        if not in_h and ln.startswith("@@ "):
            pts = ln.split(" ")
            if len(pts) >= 3:
                ospec, nspec = pts[1].lstrip("-"), pts[2].lstrip("+")
                rem_o = int(ospec.split(",")[1]) if "," in ospec else 1
                rem_n = int(nspec.split(",")[1]) if "," in nspec else 1
            out_lines.append(ln)
            continue
        if in_h:
            if ln.startswith(" ") and rem_o > 0 and rem_n > 0:
                rem_o -= 1
                rem_n -= 1
            elif ln.startswith("-") and rem_o > 0:
                rem_o -= 1
            elif ln.startswith("+") and rem_n > 0:
                rem_n -= 1
            out_lines.append(ln)
            continue
        if ln.startswith("--- a/"):
            cur_old_path = ln[6:]
            out_lines.append(ln)
        elif ln == "+++ /dev/null" and cur_old_path:
            out_lines.append(f"+++ b/{cur_old_path}")
        else:
            out_lines.append(ln)
    return "\n".join(out_lines) + ("\n" if out_lines else "")


@dataclass(frozen=True)
class CoverageCheckOutcome:
    passed: bool
    inconclusive: bool
    matched_lines: int
    lines_a: int
    coverage_a: float
    reason: str


def check_strict_directional_coverage_below(
    reference_non_test_diff: str,
    agent_non_test_diff: str,
    *,
    max_num: int = 7,
    max_den: int = 10,
) -> CoverageCheckOutcome:
    raw_a, coll_a = count_raw_tokenized_hunk_lines(reference_non_test_diff)
    raw_b, coll_b = count_raw_tokenized_hunk_lines(agent_non_test_diff)
    if coll_a or coll_b:
        return CoverageCheckOutcome(
            passed=False,
            inconclusive=True,
            matched_lines=0,
            lines_a=0,
            coverage_a=0.0,
            reason="similarity_diff_header_collision_or_binary",
        )
    res = compare_diffs(reference_non_test_diff, agent_non_test_diff)
    lines_a = int(res["lines_a"])
    lines_b = int(res["lines_b"])
    matched = int(res["matched_lines"])
    cov = float(res["coverage_a"])
    if lines_a <= 0:
        return CoverageCheckOutcome(
            passed=False,
            inconclusive=True,
            matched_lines=0,
            lines_a=0,
            coverage_a=0.0,
            reason="reference_diff_has_zero_parseable_lines",
        )
    if (
        reference_non_test_diff.strip()
        and "@@ " in reference_non_test_diff
        and raw_a != lines_a
    ) or (
        agent_non_test_diff.strip()
        and "@@ " in agent_non_test_diff
        and raw_b != lines_b
    ):
        return CoverageCheckOutcome(
            passed=False,
            inconclusive=True,
            matched_lines=matched,
            lines_a=lines_a,
            coverage_a=cov,
            reason=f"similarity_unfaithful_line_count:a({raw_a}!={lines_a}),b({raw_b}!={lines_b})",
        )
    strictly_below = (matched * max_den) < (lines_a * max_num)
    return CoverageCheckOutcome(
        passed=strictly_below,
        inconclusive=False,
        matched_lines=matched,
        lines_a=lines_a,
        coverage_a=cov,
        reason="below_threshold"
        if strictly_below
        else f"coverage_reached_or_exceeded_threshold:{cov:.4f}",
    )
