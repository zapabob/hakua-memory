"""Local helpers need runtime paths and only the writer needs device selection."""

import subprocess
import sys

import pytest

from hakua_memory._runtime import local_process_env


@pytest.mark.parametrize("writer", [True, False])
def test_local_helper_runtime(monkeypatch, writer):
    monkeypatch.setenv("SERVICE_SETTING", "parent-only")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    env = local_process_env(writer=writer)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; print('SERVICE_SETTING' in os.environ, bool(os.getenv('PATH')))",
        ],
        check=True,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.stdout.strip() == "False True"
    assert env.get("CUDA_VISIBLE_DEVICES") == ("2" if writer else None)
    assert env.get("GIT_TERMINAL_PROMPT") == (None if writer else "0")
