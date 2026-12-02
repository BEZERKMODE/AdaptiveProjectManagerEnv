"""Static checks on the Dockerfile; they don't need Docker (plan #67-#70)."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")


def _instructions(dockerfile: str = DOCKERFILE):
    """(INSTRUCTION, arguments) pairs, comments dropped and continuations joined."""
    joined = re.sub(r"\\\n", " ", dockerfile)
    result = []
    for line in joined.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keyword, _, rest = line.partition(" ")
        result.append((keyword.upper(), rest.strip()))
    return result


def _args():
    return dict(
        rest.split("=", 1) for keyword, rest in _instructions() if keyword == "ARG" and "=" in rest
    )


def test_base_image_is_pinned():
    base = _args()["BASE_IMAGE"]
    image, _, tag = base.rpartition(":")
    assert image == "ghcr.io/meta-pytorch/openenv-base"
    assert tag.startswith("sha-")  # openenv-base has no version tags; never `latest`


def test_every_stage_uses_the_base_image_arg():
    froms = [rest.split()[0] for keyword, rest in _instructions() if keyword == "FROM"]
    assert froms and all(f == "${BASE_IMAGE}" for f in froms)
