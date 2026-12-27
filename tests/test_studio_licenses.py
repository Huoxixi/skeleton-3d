# SPDX-License-Identifier: GPL-3.0-only
"""The project license must stay distinct from the bundled components."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "studio"
META = json.loads((ROOT / "SOURCE.json").read_text(encoding="utf-8"))
DOCS = [
    "studio/COMPONENTS.md", "THIRD_PARTY_NOTICES.md",
    "studio/licenses/RGB-MoCap-LICENSE.txt", "studio/licenses/RGB-MoCap-THIRD_PARTY_NOTICES.md",
    "studio/rig_assets/SOURCE.md", "licenses/Apache-2.0.txt", "licenses/rtmlib-LICENSE",
    "licenses/rtmlib-NOTICE.md", "licenses/InstantHMR-LICENSE",
]


class StudioLicenses(unittest.TestCase):
    def test_source_metadata(self):
        info = META["studio"]
        self.assertEqual(info["license"], "GPL-3.0-only")
        self.assertEqual(info["license_file"], "LICENSE")
        self.assertIn("GNU GENERAL PUBLIC LICENSE", (ROOT / "LICENSE").read_text("utf-8"))
        self.assertEqual(info["ui_license"], DOCS[2])
        self.assertEqual(info["ui_notices"], DOCS[3])
        self.assertEqual(info["component_notices"], DOCS[0])
        self.assertIn("Copyright (c) 2026 RGB MoCap contributors", (ROOT / DOCS[2]).read_text("utf-8"))
        for path in DOCS:
            self.assertTrue((ROOT / path).read_text(encoding="utf-8").strip(), path)
        for path in ("studio/rgb/", "studio/assets/icons/"):
            self.assertEqual(META["exceptions"][path], "MIT")
        self.assertEqual(META["exceptions"]["studio/rig_assets/neutral.npz"], "CC0-1.0")

    @unittest.skipUnless(sys.platform == "win32" and (STUDIO / "surface.dll").exists(),
                         "Requires a compiled Windows Studio build")
    def test_help_menu_offline(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
            "QT_QPA_PLATFORM": "offscreen", "SKELETON_STUDIO_HOME": temp,
            "RGB_MOCAP_DATA": "unrelated-app",
        }), patch.object(sys, "path", [str(STUDIO), *sys.path]):
            import studio
            from rgb import paths
            from PySide6.QtCore import QTimer
            from PySide6.QtGui import QDesktopServices
            from PySide6.QtWidgets import QMenu, QPlainTextEdit, QComboBox, QTabWidget, QLabel

            app = studio.create()
            self.assertEqual(app.platformName(), "offscreen")
            self.assertEqual(paths.HOME, Path(temp).resolve())
            self.assertEqual(os.environ["RGB_MOCAP_DATA"], "unrelated-app")
            self.assertEqual(app.applicationVersion(), META["studio"]["version"])
            win = studio.Studio()
            observed = []
            errors = []

            def inspect():
                dialog = app.activeModalWidget()
                try:
                    labels = " ".join(x.text() for x in dialog.findChildren(QLabel) if x.isVisible())
                    self.assertIn("Huoxixi/skeleton-3d", labels)
                    self.assertIn("GPL-3.0-only", labels)
                    self.assertNotIn("仅供本机使用", labels)
                    tabs = dialog.findChild(QTabWidget)
                    self.assertEqual(tabs.currentIndex(), 0)
                    observed.append(tabs.widget(0).findChild(QPlainTextEdit).toPlainText())
                    tabs.setCurrentIndex(1)
                    choices = tabs.widget(1).findChild(QComboBox)
                    view = tabs.widget(1).findChild(QPlainTextEdit)
                    for index in range(choices.count()):
                        choices.setCurrentIndex(index)
                        observed.append(view.toPlainText())
                except Exception as exc:
                    errors.append(exc)
                finally:
                    if dialog:
                        dialog.reject()

            try:
                help_menu, = [m for m in win.menuBar().findChildren(QMenu) if m.title() == "Help"]
                action, = [a for a in help_menu.actions() if "Licenses" in a.text()]
                with patch.object(QDesktopServices, "openUrl", return_value=False) as external:
                    QTimer.singleShot(0, inspect)
                    action.trigger()
                    external.assert_not_called()
                if errors:
                    raise errors[0]
                self.assertEqual(observed, [(ROOT / p).read_text("utf-8-sig") for p in ["LICENSE", *DOCS]])
            finally:
                win.close()
                app.processEvents()
