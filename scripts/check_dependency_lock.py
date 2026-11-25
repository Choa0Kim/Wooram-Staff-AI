"""Fail when the packages installed in an image differ from the lock file (ai/constraints.txt).

Run inside the image, with the repository mounted read-only:

    docker run --rm -v "<wooram-staff-ai>:/repo:ro" --entrypoint python wooram-staff-ai-ai \
      /repo/scripts/check_dependency_lock.py /repo/ai/constraints.txt

It compares `pip freeze` output with the lock file and reports packages that are
missing, unexpected, or at a different version. Exit status 0 means the image was
built exactly as recorded.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def parse(lines: list[str]) -> dict[str, str]:
    packages: dict[str, str] = {}
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name, _, version = line.partition("==")
        packages[re.sub(r"[-_.]+", "-", name).lower()] = version.strip()
    return packages


def main() -> int:
    lock = parse(Path(sys.argv[1]).read_text(encoding="utf-8").splitlines())
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    installed = parse(freeze.stdout.splitlines())

    missing = sorted(set(lock) - set(installed))
    unexpected = sorted(set(installed) - set(lock))
    changed = sorted(name for name in set(lock) & set(installed) if lock[name] != installed[name])

    print(f"locked={len(lock)} installed={len(installed)} missing={len(missing)} "
          f"unexpected={len(unexpected)} changed={len(changed)}")
    for name in missing:
        print(f"  missing    {name}=={lock[name]}")
    for name in unexpected:
        print(f"  unexpected {name}=={installed[name]}")
    for name in changed:
        print(f"  changed    {name}: lock {lock[name]} != installed {installed[name]}")
    ok = not (missing or unexpected or changed)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
