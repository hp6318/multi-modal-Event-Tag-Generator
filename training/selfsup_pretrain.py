# selfsup_pretrain.py
import argparse
import sys
import torch, random, numpy as np
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))  # to import from model/ and dataset/
from dataset.build_dataset import MultimodalWindowDataset
from model.fusion_model import MultimodalFusionModel
from dataset.dataset_utils import safe_collate

# def safe_collate(batch):
#     batch_out = {}
#     for key in batch[0].keys():
#         try:
#             batch_out[key] = default_collate([b[key] for b in batch])
#         except Exception:
#             batch_out[key] = [b[key] for b in batch]
#     return batch_out


# Simple augmentations
def augment_frames(frames_tensor):
    # frames_tensor: (T,3,H,W) uint8 or float tensor
    # Basic augment: temporal jitter (shift), random horizontal flip, random crop/resize
    T, C, H, W = frames_tensor.shape
    # convert to float
    x = frames_tensor.clone()
    # temporal jitter: shift by -2..2 frames
    shift = random.randint(-2,2)
    if shift > 0:
        x = torch.cat([x[shift:], x[:shift]], dim=0)
    elif shift < 0:
        s = -shift
        x = torch.cat([x[-s:], x[:-s]], dim=0)
    # spatial flip
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    # add small color jitter as noise
    x = x + 0.01 * torch.randn_like(x)
    return x

def augment_telemetry(tele):
    # tele: (T,7)
    t = tele.clone()
    # gaussian noise
    t = t + 0.005 * torch.randn_like(t)
    # small time jitter: random shift by 0..2 frames circular
    shift = random.randint(0,2)
    if shift>0:
        t = torch.cat([t[shift:], t[:shift]], dim=0)
    return t

def nt_xent_loss(z1, z2, temperature=0.07):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    batch_size = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    labels = torch.arange(batch_size, device=z1.device)
    labels = torch.cat([labels, labels], dim=0)
    # mask out self-similarity
    mask = (~torch.eye(2*batch_size, device=z1.device).bool()).float()
    exp = torch.exp(sim) * mask
    denom = exp.sum(dim=1)
    pos = torch.exp((torch.sum(z1*z2, dim=-1)/temperature).repeat(2))
    loss = -torch.log(pos / denom)
    return loss.mean()

def train_selfsup(manifest, windows_dir, epochs=10, batch_size=32, lr=1e-4, device='cuda'):
    ds = MultimodalWindowDataset(manifest, windows_dir)  # returns frames (T,3,H,W), telemetry (T,7)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, collate_fn=safe_collate)
    
    model = MultimodalFusionModel(device=device).to(device)
    # freeze text encoder and CLIP image backbone if you want (speeds up)
    for p in model.clip.parameters():
        p.requires_grad = False
    
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)

    checkpoint_dir = Path("checkpoints_selfsup")
    checkpoint_dir.mkdir(exist_ok=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(loader, desc=f"SelfSup E{epoch+1}/{epochs}"):
            frames = batch['frames']  # (B,T,3,H,W)
            tele = batch['telemetry']  # (B,T,7)
            B = frames.shape[0]
            # create two views
            frames_v1 = torch.stack([augment_frames(f) for f in frames]).to(device)
            frames_v2 = torch.stack([augment_frames(f) for f in frames]).to(device)
            tel_v1 = torch.stack([augment_telemetry(t) for t in tele]).to(device)
            tel_v2 = torch.stack([augment_telemetry(t) for t in tele]).to(device)

            z1, _ = model(frames_v1, tel_v1, texts=None)
            z2, _ = model(frames_v2, tel_v2, texts=None)
            loss = nt_xent_loss(z1, z2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1} selfsup loss {total_loss/len(loader):.4f}")
        
        # Periodically Save checkpoints
        if (epoch+1) % 5 == 0:
            torch.save(model.state_dict(), f"{checkpoint_dir}/fusion_selfsup.pt")

    torch.save(model.state_dict(), f"{checkpoint_dir}/fusion_selfsup.pt") # final save
    print("Saved fusion_selfsup.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to the manifest.jsonl file")
    parser.add_argument("--windows_dir", type=str, required=True, help="Path to the directory containing window .npz files")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    train_selfsup(args.manifest_path, args.windows_dir,
                  epochs=args.epochs,
                  batch_size=args.batch_size,
                  lr=args.lr,
                  device=args.device)
