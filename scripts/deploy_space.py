"""
Deploy the checkout to the Hugging Face Space.

    HF_TOKEN=hf_... python scripts/deploy_space.py --version 1.2.0
    python scripts/deploy_space.py --version 1.2.0 --dry-run   # list files only

Uploads the repository folder to the Space (a Docker Space: it rebuilds from
the Dockerfile) in one commit, leaving out what .hfignore lists, and deletes
remote files that are no longer part of the upload, so files removed or
renamed here don't linger on the Space (.gitattributes is always kept).
Before uploading it sets the Space variable APM_VERSION to --version: Spaces
pass variables to the Docker build as build arguments, and the Dockerfile
turns it into the package version reported by GET /version.

Everything in the folder not matched by .hfignore is uploaded, so it only
deploys from a clean checkout: it stops if that would include any file git
doesn't track (caches, local notes, .env). .github/workflows/deploy-space.yml runs it for every
pushed v* tag. The Space id comes from --space-id, else HF_SPACE_ID, else
DEFAULT_SPACE_ID; the token from HF_TOKEN.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPACE_ID = "virustechhacks/adaptive-project-management"
VERSION_VARIABLE = "APM_VERSION"
# Release versions as tagged (vX.Y.Z, optionally with a pre-release part).
VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?")


def ignore_patterns(path: Path) -> List[str]:
    """The patterns in an .hfignore file, for upload_folder(ignore_patterns=...).

    huggingface_hub matches them with fnmatch against the path relative to the
    folder (`*` also matches `/`), and a pattern ending in `/` matches
    everything under that directory. It has no `!` negation, so that is
    rejected rather than silently ignored.
    """
    patterns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("!"):
            raise ValueError(f"{path.name}: negated patterns are not supported: {line!r}")
        patterns.append(line)
    return patterns


def files_to_upload(root: Path, patterns: List[str]) -> List[str]:
    """The files upload_folder would send, as paths relative to root."""
    from huggingface_hub.utils import DEFAULT_IGNORE_PATTERNS, filter_repo_objects

    # The same listing and filter upload_folder uses, defaults (.git and
    # .cache/huggingface) included.
    files = sorted(p.relative_to(root).as_posix() for p in root.glob("**/*") if p.is_file())
    return list(filter_repo_objects(files, ignore_patterns=[*patterns, *DEFAULT_IGNORE_PATTERNS]))


def untracked(root: Path, files: List[str]) -> List[str]:
    """The files in `files` that git doesn't track in the checkout at root."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    tracked = set(listed.split("\0"))
    return [name for name in files if name not in tracked]


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy the checkout to the Hugging Face Space.")
    parser.add_argument(
        "--space-id",
        default=os.environ.get("HF_SPACE_ID") or DEFAULT_SPACE_ID,
        help=f"owner/name (default: $HF_SPACE_ID or {DEFAULT_SPACE_ID})",
    )
    parser.add_argument("--version", required=True, help="release version, e.g. 1.2.0 (no v)")
    parser.add_argument("--dry-run", action="store_true", help="list the files and stop")
    args = parser.parse_args()

    if not VERSION_RE.fullmatch(args.version):
        parser.error(f"--version must look like 1.2.0 or 1.2.0rc1, got {args.version!r}")

    patterns = ignore_patterns(REPO_ROOT / ".hfignore")
    files = files_to_upload(REPO_ROOT, patterns)
    for required in ("README.md", "Dockerfile", "pyproject.toml"):
        if required not in files:
            sys.exit(f"error: {required} would not be uploaded; check .hfignore")
    print(f"{len(files)} files for {args.space_id} (version {args.version}):")
    for name in files:
        print(f"  {name}")
    extra = untracked(REPO_ROOT, files)
    if extra:
        print(f"error: {len(extra)} of these files are not tracked by git (deploy from a clean")
        print("checkout, or add them to .hfignore):")
        for name in extra[:20]:
            print(f"  {name}")
        sys.exit(1)
    if args.dry_run:
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("error: set HF_TOKEN to a Hugging Face token with write access to the Space")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.add_space_variable(
        args.space_id,
        VERSION_VARIABLE,
        args.version,
        description="Package version for the Docker build (set by scripts/deploy_space.py)",
    )
    commit = api.upload_folder(
        repo_id=args.space_id,
        repo_type="space",
        folder_path=REPO_ROOT,
        ignore_patterns=list(patterns),  # upload_folder appends its defaults in place
        # Every remote file not in this upload is deleted, so the Space
        # mirrors the checkout (huggingface_hub always keeps .gitattributes).
        delete_patterns="*",
        commit_message=f"Deploy v{args.version}",
    )
    print(f"Deployed: {commit.commit_url}")


if __name__ == "__main__":
    main()
