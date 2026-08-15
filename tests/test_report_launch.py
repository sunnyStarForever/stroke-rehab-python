import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from ui.pages.reports_page import ReportsPage


class ReportExternalLaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._history_patch = patch.object(ReportsPage, "_load_history")
        self._history_patch.start()
        config = SimpleNamespace(report_render_mode="external")
        self.page = ReportsPage(config)

    def tearDown(self):
        self.page.shutdown()
        self.page.deleteLater()
        self._history_patch.stop()

    def test_refresh_never_opens_directory_or_existing_report(self):
        self.assertIsNone(self.page._current_report_path)
        with patch("ui.pages.reports_page.QDesktopServices.openUrl") as open_url:
            self.page.refresh_render_mode()
        open_url.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "session_report.html"
            report.write_text("<html>report</html>", encoding="utf-8")
            self.page._current_report_path = report
            self.page._set_report_html("<html>report</html>", report.parent)
            with patch("ui.pages.reports_page.QDesktopServices.openUrl") as open_url:
                self.page.refresh_render_mode()
            open_url.assert_not_called()

    def test_new_report_is_opened_once_and_targets_report_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "session_report.html"
            report.write_text("<html>report</html>", encoding="utf-8")

            with (
                patch(
                    "ui.pages.reports_page.QTimer.singleShot",
                    side_effect=lambda _delay, callback: callback(),
                ) as single_shot,
                patch("ui.pages.reports_page.QDesktopServices.openUrl") as open_url,
            ):
                self.page._on_report_loaded(
                    self.page._report_generation,
                    "<html>report</html>",
                    "报告文件：session_report.html",
                    "",
                    str(report.parent),
                    str(report),
                )

            single_shot.assert_called_once()
            open_url.assert_called_once()
            opened_url = open_url.call_args.args[0]
            self.assertEqual(
                Path(opened_url.toLocalFile()).resolve(),
                report.resolve(),
            )

    def test_explicit_open_requires_a_report_file(self):
        with patch("ui.pages.reports_page.QDesktopServices.openUrl") as open_url:
            self.page._open_full_report()
        open_url.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "session_report.html"
            report.write_text("<html>report</html>", encoding="utf-8")
            self.page._current_report_path = report
            with patch("ui.pages.reports_page.QDesktopServices.openUrl") as open_url:
                self.page._open_full_report()
            open_url.assert_called_once()
            self.assertEqual(
                Path(open_url.call_args.args[0].toLocalFile()).resolve(),
                report.resolve(),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
