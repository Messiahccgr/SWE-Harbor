"""Docker must copy public resources with permissions usable by the agent UID."""

import os
from pathlib import Path
from unittest.mock import patch

from harbor.swe_ark.docker_env import SWEArkDockerEnvironment


def test_docker_seed_permissions_under_private_umask(tmp_path: Path) -> None:
    env = object.__new__(SWEArkDockerEnvironment)
    env.environment_dir = tmp_path
    doc = {
        "writable_repo_roots": {"primary": "/workspace"},
        "repo_trees_b64": {"primary": {"main.py": ""}},
        "readonly_companions_b64": {"helper": {"lib.py": ""}},
        "public_inputs_b64": {"examples/one.txt": ""},
    }
    seed = tmp_path / "seed"
    previous = os.umask(0o077)
    try:
        seed.mkdir()
        with patch("harbor.swe_ark.docker_env.read_authorized_seed", return_value=doc):
            env.stage_public_seed(seed)
    finally:
        os.umask(previous)

    assert seed.stat().st_mode & 0o077 == 0
    for name in (
        "opt/swe-agent-probe/_swe_hb_agent_selftest_plugin.py",
        "companions/helper/lib.py",
        "inputs/examples/one.txt",
    ):
        path = seed / name
        assert path.stat().st_mode & 0o007 == 0o004
        for parent in path.parents:
            if parent == seed:
                break
            assert parent.stat().st_mode & 0o007 == 0o005
