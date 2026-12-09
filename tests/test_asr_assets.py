from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from k1_voice import assets, audio


class ASRAssetsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "model"
        self.model.mkdir()
        self.weights = self.model / "weights.bin"
        self.weights.write_bytes(b"test model fixture")
        self.config = self.model / "config.json"
        self.config.write_text("{}")
        self.manifest = {"faster": ("unused", "unused", self.weights.name,
                         sha256(self.weights.read_bytes()).hexdigest(),
                         (self.weights.name, self.config.name))}
        manifests = patch.object(assets, "MODELS", self.manifest)
        manifests.start()
        self.addCleanup(manifests.stop)

    def test_default_decoder_rejects_undeclared_weight_bytes_before_loading(self):
        self.weights.write_bytes(b"different fixture content")
        with patch.object(audio, "model_path", return_value=self.model):
            with self.assertRaisesRegex(ValueError, "weights checksum"):
                audio.decoder("faster")

    def test_default_decoder_requires_companion_files_before_loading(self):
        self.config.unlink()
        with patch.object(audio, "model_path", return_value=self.model):
            with self.assertRaisesRegex(ValueError, "Incomplete faster snapshot.*config.json"):
                audio.decoder("faster")

    def test_setup_does_not_link_an_incomplete_snapshot(self):
        self.config.unlink()
        destination = self.model.parent / "selected"
        download = Mock(return_value=self.model)
        with patch.object(assets, "model_path", return_value=destination), patch.dict(
            "sys.modules", {"huggingface_hub": SimpleNamespace(snapshot_download=download)}
        ):
            with self.assertRaisesRegex(ValueError, "Incomplete faster snapshot"):
                assets.fetch_model("faster")
        self.assertFalse(destination.exists())
        self.assertFalse(destination.is_symlink())
