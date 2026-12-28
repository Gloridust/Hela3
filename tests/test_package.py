"""Everything a fresh clone needs is either in the repository or listed with a download link."""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import download_models as dm  # noqa: E402

MANIFEST = dm.load_manifest()
WEIGHTS = re.compile(r"[\w.-]+\.(?:safetensors|gguf|onnx|pth|ckpt|tflite|task)\b")


class Package(unittest.TestCase):
    def test_every_weight_file_named_anywhere_has_a_source(self):
        known = {Path(e["dest"]).name for e in MANIFEST["models"]} | {Path(b["path"]).name for b in MANIFEST["bundled"]}
        known |= {"my.safetensors", "model.tflite", ".identity.safetensors"}  # placeholders in usage texts, a temporary file
        missing = {}  # extended_modules.json and recipes.json carry their own sources
        for folder in ("scripts", "comfyui", "presets", "systemd", "config"):
            for f in (REPO / folder).rglob("*"):
                if f.suffix in (".py", ".json", ".sh", ".in", ".txt", ".html", ".js") and f.name not in ("extended_modules.json", "recipes.json"):
                    for name in WEIGHTS.findall(f.read_text(encoding="utf-8")):
                        if name not in known:
                            missing.setdefault(name, set()).add(f.name)
        self.assertEqual(missing, {})

    def test_entries_are_complete(self):
        ids = [e["id"] for e in MANIFEST["models"]]
        self.assertEqual(len(ids), len(set(ids)))
        for e in MANIFEST["models"]:
            self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$", e["id"])
            self.assertTrue(e["size"] and e["license"] and e["repo"] and e["path"], e["id"])
            self.assertLessEqual(set(e["groups"]) - {"video"}, set(MANIFEST["groups"]), e["id"])
            self.assertTrue(dm.resolve_url(e, "https://huggingface.co").startswith("https://huggingface.co/"))

    def test_small_models_are_inside(self):
        for b in MANIFEST["bundled"]:
            self.assertEqual((REPO / b["path"]).stat().st_size, b["size"])
            self.assertEqual(dm.file_sha256(REPO / b["path"]), b["sha256"])

    def test_link_list_is_current(self):
        self.assertEqual((REPO / "docs/models.md").read_text(encoding="utf-8"), dm.markdown(MANIFEST),
                         "run: python3 download_models.py --markdown > docs/models.md")

    def test_workflows_are_valid_and_private(self):
        files = list((REPO / "comfyui").rglob("*.json"))
        self.assertGreaterEqual(len(files), 25)
        for f in files:
            text = f.read_text(encoding="utf-8")
            json.loads(text)
            self.assertNotRegex(text, r"/home/|/root/|gh[op]_|hf_[A-Za-z]{20}", f.name)

    def test_documents_name_existing_files(self):
        for doc in [REPO / "README.md", *(REPO / "docs").glob("*.md")]:
            for link in re.findall(r"\]\(((?!https?:|#)[^)#]+)", doc.read_text(encoding="utf-8")):
                self.assertTrue((doc.parent / link).exists(), f"{doc.name}: {link}")

    def test_scripts_parse(self):
        for f in [*REPO.glob("*.sh"), *(REPO / "scripts").glob("*.sh")]:
            self.assertEqual(subprocess.run(["bash", "-n", str(f)]).returncode, 0, f.name)


if __name__ == "__main__":
    unittest.main()
