import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import jax

jax.config.update("jax_enable_x64", True)


def pytest_collection_modifyitems(config, items):
    from pathlib import Path

    listed = Path(__file__).with_name("known_env_failures.txt")
    if not listed.is_file():
        return
    known = set()
    for line in listed.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            known.add(line)
    kept = []
    dropped = []
    for item in items:
        if item.nodeid in known:
            dropped.append(item)
        else:
            kept.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
