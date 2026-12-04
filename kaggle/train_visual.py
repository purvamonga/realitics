"""Retrain the visual model on the FakeAVCeleb TRAIN split (identity-disjoint from val and test).

Warm-starts Xception from the FaceForensics++-style checkpoint, then trains the BiLSTM on its features.
Same frame sampling and face crop as inference (realitics.nets). Selection uses validation AUC only.
Label: FakeVideo-* = 1, RealVideo-* = 0 (the audio track is not this model's business).
"""
import copy
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN
from PIL import Image
from sklearn.metrics import roc_auc_score

from realitics import nets

SEED, FRAME_BATCH, XC_EPOCHS, LSTM_EPOCHS = 42, 32, 6, 20


def crops(rows, mtcnn):
    """[(float16 faces (T,3,160,160), label)] for clips with at least one face."""
    out = []
    for n, r in enumerate(rows, 1):
        cap, faces, i = cv2.VideoCapture(r["path"]), [], 0
        while i < nets.FRAME_INTERVAL * nets.MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if i % nets.FRAME_INTERVAL == 0:
                face = mtcnn(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if face is not None:
                    faces.append(face.half().cpu())
            i += 1
        cap.release()
        if faces:
            out.append((torch.stack(faces), int(r["category"].startswith("FakeVideo"))))
        if n % 200 == 0:
            print(f"  face crops {n}/{len(rows)}", flush=True)
    return out


@torch.no_grad()
def frame_eval(model, data, dev):
    model.eval()
    ys, ps = [], []
    for faces, y in data:
        logit, _ = model(nets.xception_input(faces.to(dev)))
        ps += torch.sigmoid(logit).cpu().tolist()
        ys += [y] * len(faces)
    return roc_auc_score(ys, ps)


@torch.no_grad()
def features(model, data, dev):
    model.eval()
    return [(model(nets.xception_input(f.to(dev)))[1].cpu(), y) for f, y in data]


def batches(items, size, shuffle):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    for a in range(0, len(order), size):
        yield [items[i] for i in order[a:a + size]]


def seq_logits(model, batch, dev):
    lengths = torch.tensor([len(f) for f, _ in batch])
    x = torch.nn.utils.rnn.pad_sequence([f for f, _ in batch], batch_first=True).to(dev)
    return model(x, lengths), torch.tensor([float(y) for _, y in batch], device=dev)


def train(rows, models_dir, out_dir):
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(**nets.MTCNN_KWARGS, device=dev)
    tr = crops([r for r in rows if r["split"] == "train"], mtcnn)
    va = crops([r for r in rows if r["split"] == "val"], mtcnn)
    frames = [(clip, j, y) for clip, (f, y) in enumerate(tr) for j in range(len(f))]
    n_fake = sum(y for _, _, y in frames)
    weight = torch.tensor((len(frames) - n_fake) / max(n_fake, 1), device=dev)
    print(f"train clips {len(tr)}, frames {len(frames)} ({n_fake} fake); val clips {len(va)}")

    xc = nets.load_state(nets.DeepfakeXception(), models_dir / "xception_ft.pt", dev)
    opt = torch.optim.AdamW([{"params": xc.backbone.parameters(), "lr": 1e-5},
                             {"params": xc.classifier.parameters(), "lr": 1e-4}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best, best_state, stale = frame_eval(xc, va, dev), copy.deepcopy(xc.state_dict()), 0
    print(f"warm start, frame val AUC {best:.4f}")
    for ep in range(XC_EPOCHS):
        xc.train()
        total = 0.0
        for b in batches(frames, FRAME_BATCH, True):
            x = nets.xception_input(torch.stack([tr[c][0][j] for c, j, _ in b]).to(dev))
            flip = torch.rand(len(x), device=dev) < 0.5
            x[flip] = x[flip].flip(-1)
            y = torch.tensor([float(v) for _, _, v in b], device=dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logit, _ = xc(x)
                loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(b)
        auc = frame_eval(xc, va, dev)
        print(f"xception epoch {ep + 1}: loss {total / len(frames):.4f} frame val AUC {auc:.4f}", flush=True)
        if auc > best:
            best, best_state, stale = auc, copy.deepcopy(xc.state_dict()), 0
        else:
            stale += 1
            if stale >= 2:
                break
    xc.load_state_dict(best_state)
    torch.save(best_state, out_dir / "xception_favc.pt")

    ftr, fva = features(xc, tr, dev), features(xc, va, dev)
    lstm = nets.DeepfakeBiLSTM().to(dev)
    pos = sum(y for _, y in ftr)
    weight = torch.tensor((len(ftr) - pos) / max(pos, 1), device=dev)
    opt = torch.optim.Adam(lstm.parameters(), lr=1e-4)
    best, best_state = -1.0, None
    for ep in range(LSTM_EPOCHS):
        lstm.train()
        for b in batches(ftr, 8, True):
            logit, y = seq_logits(lstm, b, dev)
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        lstm.eval()
        with torch.no_grad():
            ps = [p for b in batches(fva, 16, False) for p in torch.sigmoid(seq_logits(lstm, b, dev)[0]).cpu().tolist()]
        auc = roc_auc_score([y for _, y in fva], ps)
        print(f"bilstm epoch {ep + 1}: val AUC {auc:.4f}", flush=True)
        if auc > best:
            best, best_state = auc, copy.deepcopy(lstm.state_dict())
    torch.save(best_state, out_dir / "bilstm_favc.pt")
