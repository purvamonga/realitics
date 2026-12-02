# Paste into a Kaggle notebook (Add Input -> upload the 3 files from models/ as a private dataset).
# Read-only: prints exact tensor shapes and stored settings. Uses weights_only=True (no code execution).
import glob, torch, hashlib

files = glob.glob("/kaggle/input/**/*", recursive=True)
files = [f for f in files if f.endswith(".zip") or f.endswith((".pt", ".pth"))]
for f in sorted(files):
    print("=" * 80); print(f)
    print("sha256:", hashlib.sha256(open(f, "rb").read()).hexdigest())
    ckpt = torch.load(f, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
        print("stored settings:", meta)
        sd = ckpt["model_state_dict"]
    else:
        print("top-level keys (non-tensor):", [k for k, v in ckpt.items() if not hasattr(v, "shape")])
        sd = {k: v for k, v in ckpt.items() if hasattr(v, "shape")}
    for k, v in sd.items():
        print(f"{k:60s} {tuple(v.shape)} {v.dtype}")
