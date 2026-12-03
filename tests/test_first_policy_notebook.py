"""The tutorial notebook examples/first_policy.ipynb runs (plan #131).

Its code cells are executed in one namespace, in order, as Jupyter would, so
no notebook runner is needed.
"""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "examples" / "first_policy.ipynb"


def _code() -> str:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )


def test_the_notebook_code_runs_and_its_policy_beats_idle():
    namespace: dict = {"__name__": "first_policy"}
    exec(compile(_code(), str(NOTEBOOK), "exec"), namespace)
    scores = namespace["scores"]
    assert set(scores) == {"idle", "first_policy", "heuristic"}
    for first, idle in zip(scores["first_policy"], scores["idle"]):
        assert 0.0 <= first <= 1.0
        assert first > idle
