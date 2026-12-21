from pathlib import Path

import pytest

from harbor.swe_ark.bundle import (
    build_neutral_git_admin,
    materialize_workspace_and_git_view,
)
from harbor.swe_ark.errors import BundleIntegrityError


def test_handoff_keeps_tracked_ignored_files_and_rejects_extra_files(tmp_path: Path):
    files = {
        ".gitignore": b".python-version\noutput/\n",
        "examples/app/.python-version": b"3.12\n",
        "output/run [demo]": b"#!/bin/sh\nexit 0\n",
        "src/app.py": b"answer = 1\n",
    }
    modes = {path: "100644" for path in files}
    modes["output/run [demo]"] = "100755"
    admin = build_neutral_git_admin(files, modes)
    assert admin == build_neutral_git_admin(files, modes)
    materialize_workspace_and_git_view(
        ws_root=tmp_path / "clean",
        files=files,
        modes=modes,
        git_admin=admin,
        expected_mode="A",
    )
    assert (tmp_path / "clean/examples/app/.python-version").read_bytes() == b"3.12\n"

    with pytest.raises(BundleIntegrityError) as caught:
        materialize_workspace_and_git_view(
            ws_root=tmp_path / "extra",
            files={**files, "output/untracked": b"extra"},
            modes={**modes, "output/untracked": "100644"},
            git_admin=admin,
            expected_mode="A",
        )
    assert caught.value.code == "untracked_or_dirty_restored_worktree"
