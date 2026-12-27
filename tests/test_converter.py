"""Run with python -m unittest discover -s tests. No game assets required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from wt2dcs import config, detect, files, unpack


class ConverterTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.object(config, "CONFIG", self.root / "settings.json"))

    def install(self):
        game, dcs = self.root / "game", self.root / "dcs"
        packs = game / "content/base/res"
        (packs / "aircrafts").mkdir(parents=True)
        (packs / "aircrafts/test.grp").touch()
        (packs / "dynModelDesc.bin").touch()
        for sub in ("Bazar", "CoreMods"):
            (dcs / sub).mkdir(parents=True)
        config.setup(game, dcs, self.root / "data", threads=1)

    def test_setup(self):
        with self.assertRaisesRegex(ValueError, "War Thunder"):
            config.setup(self.root, self.root)
        self.assertFalse(config.CONFIG.exists())
        self.install()
        self.assertEqual(config.load()["threads"], 1)

    def test_skin_zip(self):
        self.install()
        z = self.root / "skin.zip"
        with ZipFile(z, "w") as archive:
            archive.writestr("skin/f-86f-2.blk", "")
        with patch("wt2dcs.models.units", return_value={"f_86f2": None}):
            self.assertIn("f86f", detect(files(z))["f_86f2"])
            with self.assertRaisesRegex(ValueError, "No .blk"):
                detect([])
        with ZipFile(z, "a") as archive:
            archive.writestr("../escape", "")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            unpack(z, self.root / "out")
        self.assertFalse((self.root / "escape").exists())

    def test_material_names(self):
        self.install()
        from wt2dcs.models import materials
        row = dict(cls="paint", tex={0: "nose_c*", 2: "nose_n*", 4: "detail_n*"})
        other = dict(cls="paint", tex={0: "nose_a*", 4: "detail_n*"})
        names, text = materials([row, row, other, dict(cls="glass", tex={})])
        self.assertEqual(names, ["nose_detail", "nose_detail", "nose_detail_1", "glass"])
        self.assertIn("map_Kd textures/nose_c.dds", text)

    def test_repair_checksum_and_offline(self):
        with patch.object(config, "urlopen", side_effect=OSError("offline")):
            with self.assertRaisesRegex(ValueError, "Cannot download"):
                config.repair_model(self.root)
        (self.root / "models/big-lama.pt").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "checksum"):
            config.repair_model(self.root)

