"""Fetch the pretrained lip-sync model (about 190 MB download in total).

Wav2Lip code and weights are for research / non-commercial use only. Neither is committed to this
repository. Weights source: https://huggingface.co/Nekochu/Wav2Lip (mirror of the authors' release).
"""
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO, WEIGHTS = ROOT / "third_party" / "Wav2Lip", ROOT / "models" / "lipsync_expert.pth"
URL = "https://huggingface.co/Nekochu/Wav2Lip/resolve/main/lipsync_expert.pth"

if not REPO.is_dir():
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/Rudrabha/Wav2Lip.git", str(REPO)], check=True)
if not WEIGHTS.is_file():
    part = WEIGHTS.with_suffix(".part")
    urllib.request.urlretrieve(URL, part)
    part.rename(WEIGHTS)
print("lip-sync ready:", REPO, WEIGHTS, f"{WEIGHTS.stat().st_size / 1e6:.0f} MB")
