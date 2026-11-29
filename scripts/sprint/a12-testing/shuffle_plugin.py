"""pytest plugin that runs the collected tests in a seeded random order (sprint a12-testing isolation runs).

    PYTHONPATH=scripts/sprint/a12-testing SHUFFLE_SEED=1 SHUFFLE_MODE=within $PY -m pytest -p shuffle_plugin

SHUFFLE_MODE=within shuffles the files and the tests inside each file but keeps each file's tests together (module
fixtures are built once); SHUFFLE_MODE=all shuffles every test. SHUFFLE_ORDER_FILE, if set, receives the order run.
Without SHUFFLE_SEED the plugin does nothing. FIXTURE_DUMP, if set, receives every collected test's fixture closure
as JSON (used by classify.py to mark the tests that depend on the shared session workspace).
"""

import json
import os
import random


def pytest_collection_finish(session):
    if os.environ.get("FIXTURE_DUMP"):
        with open(os.environ["FIXTURE_DUMP"], "w") as fh:
            json.dump({item.nodeid: list(getattr(item, "fixturenames", [])) for item in session.items}, fh)


def pytest_collection_modifyitems(session, config, items):
    seed = os.environ.get("SHUFFLE_SEED")
    if seed is None:
        return
    rnd = random.Random(int(seed))
    if os.environ.get("SHUFFLE_MODE", "all") == "all":
        rnd.shuffle(items)
    else:
        groups: dict[str, list] = {}
        for item in items:
            groups.setdefault(str(item.path), []).append(item)
        files = list(groups)
        rnd.shuffle(files)
        order = []
        for f in files:
            rnd.shuffle(groups[f])
            order += groups[f]
        items[:] = order
    if os.environ.get("SHUFFLE_ORDER_FILE"):
        with open(os.environ["SHUFFLE_ORDER_FILE"], "w") as fh:
            fh.write("\n".join(item.nodeid for item in items) + "\n")
