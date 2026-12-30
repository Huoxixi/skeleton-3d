# SPDX-License-Identifier: GPL-3.0-only
"""Review the Git index before publication. This is a guardrail, not a rights review."""

from hashlib import sha256
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
# Only this exact public CC0-derived neutral mesh is allowed. Other NPZ
# files can carry personal motion data or proprietary model parameters.
ASSETS = {
    # Pin the reviewed Studio examples, including the attributed CC BY excerpt.
    "docs/images/jumping-jacks.webp": "e5fbee30eaebd302fc0e50b80e21ca637d403c3a26cad971b5392e02ab3ef7d2",
    "docs/images/jumping-jacks.mp4": "a87b8e2bea69c5a48b0051f93a92ec822a32e95434ab6cab5289a2e073210e32",
    "docs/images/studio-workspace.png": "c73e6935f3d899f37742ca1c3251ea6dd7a669749b2e361c1000edb3192c2265",
    "docs/images/studio-motion.gif": "151c6bf2195840b79fcf20f52ffedfe4cac594dca8ecfb35398bbbe6eb3878b9",
    "studio/rig_assets/neutral.npz": "4152fe9a2ae933c9b265c3dfaccc6f59c93033a7afb4459cb2cfd7a4205a2ea6",
}
FILES = {
    *ASSETS, "studio/license_view.py", "tests/test_studio_licenses.py", "studio/rig_assets/SOURCE.md", "studio/COMPONENTS.md", "studio/RUN.md",
    "studio/native/build.cmd", "studio/native/surface.cpp", "studio/Diagnose.cmd",
    "studio/assets/icons/check.svg", "studio/assets/icons/pause.svg", "studio/assets/icons/play.svg",
    "studio/licenses/RGB-MoCap-LICENSE.txt", "studio/licenses/RGB-MoCap-THIRD_PARTY_NOTICES.md",
    "docs/studio-validation.md", "studio/hand_detail.py", "studio/hand_reconstruction.py",
    "studio/torso_motion.py", "studio/rig.py", "studio/studio.py", "studio/worker.py",
    ".gitattributes", ".gitignore", "LICENSE", "SOURCE.json", "pyproject.toml",
    "licenses/rtmlib-LICENSE", "licenses/rtmlib-NOTICE.md", "licenses/InstantHMR-LICENSE",
    "configs/native-dance-face-landmarks.json",
    "licenses/Apache-2.0.txt", "configs/skeleton-temporal-3d-research.json",
    ".github/workflows/ci.yml", ".github/pull_request_template.md",
}
NAMES = re.compile(
    r"(?:[A-Z][A-Z_]*(?:\.en)?\.md|(?:docs|\.github/ISSUE_TEMPLATE)/[^/]+\.md|"
    r"studio/(?:rgb/|tools/)?[a-z0-9_]+\.py|"
    r"(?:src/privacy_skeleton(?:/_rtmlib(?:/tools(?:/(?:object_detection|pose_estimation))?)?)?|tools(?:/native)?|examples|tests)/[a-z0-9_]+\.py)"
)
SENSITIVE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{30,}|"
    r"gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{32,}|"
    r"https?://[^/\s]+:[^/\s]+@|[A-Za-z]:[\\/]Users[\\/]|/(?:home|Users)/[^/\s]+/|"
    r"(?i:(?:password|api[_-]?key|access[_-]?token)\s*[:=]\s*['\"][^'\"]{8,})"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def review():
    entries = git("ls-files", "--stage", "-z").decode("utf-8").split("\0")
    checked = set()
    for entry in filter(None, entries):
        info, path = entry.split("\t", 1)
        mode, oid, stage = info.split()
        if stage != "0" or mode not in {"100644", "100755"} or (path not in FILES and not NAMES.fullmatch(path)):
            raise SystemExit(f"Unreviewed file or mode: {path}")
        data = git("cat-file", "blob", oid)
        if path in ASSETS:
            if sha256(data).hexdigest() != ASSETS[path]:
                raise SystemExit(f"Review changed Studio asset: {path}")
        elif len(data) > 256 * 1024 or b"\0" in data or SENSITIVE.search(data.decode("utf-8")):
            raise SystemExit(f"Review binary, size or sensitive content: {path}")
        checked.add(path)
    required = FILES | {"README.md", "THIRD_PARTY_NOTICES.md", "SECURITY.md", "CONTRIBUTING.md"}
    if required - checked:
        raise SystemExit(f"Missing required files: {sorted(required - checked)}")
    print(f"Checked {len(checked)} tracked files, including {len(ASSETS)} pinned asset(s)")


if __name__ == "__main__":
    review()
