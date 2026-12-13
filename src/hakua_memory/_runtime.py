"""Runtime settings for local Git queries and offline model writers."""

import os

_RUNTIME = frozenset(
    {
        "PATH",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMW6432",
        "PROGRAMDATA",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
    }
)
_WRITER = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "CUDA_PATH",
        "CUDA_HOME",
        "OMP_NUM_THREADS",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
    }
)


def local_process_env(*, writer: bool = False) -> dict[str, str]:
    """Select OS and device settings directly so arbitrary parent variables stay private."""
    allowed = _RUNTIME | _WRITER if writer else _RUNTIME
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    if writer:
        env["PYTHONUTF8"] = "1"
    else:
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_OPTIONAL_LOCKS"] = "0"
    return env
