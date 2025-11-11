# projector_train.py (train linear map fused_emb -> sentence-embed)
import numpy as np, torch
import argparse
from pathlib import Path
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys
import os

sys.path.append(str(Path(__file__).parent.parent))  # to import from model/ and dataset/
from dataset.build_dataset import MultimodalWindowDataset
from model.fusion_model import MultimodalFusionModel
from dataset.dataset_utils import safe_collate

def train_projector(manifest, windows_dir, checkpoint_path, fusion_ckpt="fusion_selfsup.pt", text_model="all-MiniLM-L6-v2", epochs=100, lr = 1e-3,device='cuda'):
    ds = MultimodalWindowDataset(manifest, windows_dir)

    model = MultimodalFusionModel(device=device)
    model.load_state_dict(torch.load(fusion_ckpt, map_location=device))
    model.to(device).eval()

    text_encoder = SentenceTransformer(text_model, device=device)
    # collect pairs
    X, Y = [], []
    for item in tqdm(ds, desc="Encoding for projector training"):
        if item['notes']=="":
            continue
        
        frames = item['frames'].unsqueeze(0).to(device)
        tele = item['telemetry'].unsqueeze(0).to(device)
        with torch.no_grad():
            femb, _ = model(frames, tele, texts=None)
        x = femb.cpu().numpy()[0]
        text_to_encode = str(item['notes'].item())
        y = text_encoder.encode([text_to_encode], convert_to_numpy=True)[0]
        X.append(x); Y.append(y)
    X = torch.tensor(np.vstack(X), dtype=torch.float32)
    Y = torch.tensor(np.vstack(Y), dtype=torch.float32)
    print("Collected", X.shape[0], "pairs for projector training")
    # linear projector
    W = torch.nn.Linear(X.shape[1], Y.shape[1]).to(device)
    opt = torch.optim.AdamW(W.parameters(), lr=lr)
    for epoch in tqdm(range(epochs), desc="Projector Training"):
        perm = torch.randperm(X.shape[0])
        loss_epoch = 0.0
        for i in tqdm(range(0, X.shape[0], 128), desc="Batches", leave=False):
            idx = perm[i:i+128]
            xb = X[idx].to(device); yb = Y[idx].to(device)
            pred = W(xb)
            loss = torch.nn.functional.mse_loss(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_epoch += loss.item()
        if epoch%10==0:
            print("Epoch", epoch, "loss", loss_epoch)
    
    os.makedirs(checkpoint_path, exist_ok=True)

    torch.save(W.state_dict(), f"{checkpoint_path}/fused_to_text_proj.pt")
    print(f"Saved {checkpoint_path}/fused_to_text_proj.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to the manifest.jsonl file")
    parser.add_argument("--windows_dir", type=str, required=True, help="Path to the directory containing window .npz files")
    parser.add_argument("--fusion_checkpoint", type=str, required=True, help="Path to the fusion model checkpoint")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    train_projector(args.manifest_path, args.windows_dir,
                    checkpoint_path="checkpoints_projector",
                    fusion_ckpt=args.fusion_checkpoint,
                    epochs=args.epochs,
                    lr=args.lr,
                    device=args.device)
