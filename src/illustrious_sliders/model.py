"""Resolve the publisher checkpoint and its SDXL configuration."""
from hashlib import file_digest
from importlib.resources import files
import json
from pathlib import Path

REPO = "OnomaAIResearch/Illustrious-XL-v2.0"
REVISION = "69459c1fe6f46db41ab31e6114f05acc0e06bcaa"
FILENAME = "Illustrious-XL-v2.0.safetensors"
SHA256 = "c2a1a3eaa13d4c107dc7e00c3fe830cab427aa026362740ea094745b3422a331"
CONFIG_REPO = "stabilityai/stable-diffusion-xl-base-1.0"
CONFIG_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
CONFIG_HASHES = json.loads(files(__package__).joinpath("config-hashes.json").read_text())
IDENTITY = dict(checkpoint=REPO, revision=REVISION, sha256=SHA256,
                config_revision=CONFIG_REVISION, targets="unet.mid_block.attentions.0")


def verify(root):
    root = Path(root)
    for path, expected in [(root / FILENAME, SHA256), *(
            (root / "sdxl-config" / name, sha) for name, sha in CONFIG_HASHES.items())]:
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"checksum differs for {path}")
    return root


def download(root):
    from huggingface_hub import hf_hub_download, snapshot_download
    root = Path(root)
    hf_hub_download(REPO, FILENAME, revision=REVISION, local_dir=root)
    snapshot_download(CONFIG_REPO, revision=CONFIG_REVISION, allow_patterns=list(CONFIG_HASHES),
                      local_dir=root / "sdxl-config")
    return verify(root)
