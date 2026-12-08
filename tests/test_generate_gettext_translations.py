import json
import tempfile
import unittest
from pathlib import Path

from tools.generate_gettext_translations import generate, po_literal


class GettextTranslationTests(unittest.TestCase):
    def test_zero_width_space_after_closing_quote(self) -> None:
        self.assertEqual(po_literal('"Drucker"​'), "Drucker")

    def test_reads_qidistudio_catalog_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, "src"), Path(tmp, "out")
            catalog = source / "qdt" / "i18n" / "de"
            catalog.mkdir(parents=True)
            (catalog / "QIDIStudio_de.po").write_text(
                'msgid ""\nmsgstr ""\n\nmsgid "Layer height"\nmsgstr "Schichthöhe"\n\n', encoding="utf-8"
            )
            output.mkdir()
            (output / "print_config_def.json").write_text(
                json.dumps({"layer_height": {"label": "Layer height"}})
            )
            (output / "process.json").write_text(json.dumps({"Layer height": ["layer_height"]}))

            generate(source, output, "QIDIStudio")

            german = json.loads((output / "translations" / "de.json").read_text())
            self.assertEqual(german["settings"]["layer_height"]["label"], "Schichthöhe")


if __name__ == "__main__":
    unittest.main()
