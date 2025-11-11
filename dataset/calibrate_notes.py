import numpy as np
import torch
from tqdm import tqdm
import sys
import os
import argparse
from sentence_transformers import SentenceTransformer
import json
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))  # to import from model/ and dataset/
from dataset.build_dataset import MultimodalWindowDataset
from model.fusion_model import MultimodalFusionModel
from dataset.dataset_utils import safe_collate


# telemetry heuristics function - SLOWING EVENT
def heuristic_slowing(tele_seg, mean_acc_threshold=-0.2):
    '''
        ['future_traj', 'past_vel', 'past_acc', 'intent']
        Shapes: (N, 3), (N, 2), (N, 2), (N,)
    '''
    acc_x = tele_seg[:, 5] 
    acc_y = tele_seg[:, 6]
    acc = np.sqrt(acc_x**2 + acc_y**2)
    mean_acc = float(np.mean(acc))
    # score in [0,1] mapping mean_accel -> confidence
    score = np.clip((mean_acc - mean_acc_threshold) / (abs(mean_acc_threshold)*3), 0.0, 1.0)
    # if mean_acc << threshold score ~1
    return float(score)

# generic telemetry_conf calculation
def telemetry_conf_for_note(note_text, tele_np):
    collected_scores = []
    # simple rules: check keywords
    note = note_text.lower()
    
    if "slow" in note or "brake" in note or "slowing" in note:
        collected_scores.append(heuristic_slowing(tele_np, mean_acc_threshold=-0.2))

    if "stop" in note or "stopped" in note:
        collected_scores.append(heuristic_slowing(tele_np, mean_acc_threshold=-0.5))

    # add more rules for "lane change", "overtake", "turn", etc.
    if "lane change" in note or "change lane" in note:
        # lateral displacement check (y coordinate diff)
        y = tele_np[:,1] if tele_np.shape[1]>=2 else np.zeros(len(tele_np))
        dy = float(np.max(y) - np.min(y))
        score = np.clip(dy/0.5, 0.0, 1.0)  # if large lateral move -> high score
        collected_scores.append(score)
    
    # fallback low confidence if no rules matched
    if collected_scores:
        return float(np.mean(collected_scores))
    else:
        return 0.2

def cosine_similarity(A, B):
  # Element-wise multiplication
  dot_product = np.sum(A * B, axis=1)

  # Magnitude of each vector
  norm_A = np.linalg.norm(A, axis=1)
  norm_B = np.linalg.norm(B, axis=1)

  # Calculate cosine similarity
  similarity = dot_product / (norm_A * norm_B)
  return similarity

def compute_note_conf(manifest_path, windows_dir, fusion_checkpoint="fusion_selfsup.pt",
                      text_encoder_model="all-MiniLM-L6-v2", fused_to_text_proj_checkpoint=None, alpha=0.6, beta=0.2, gamma=0.2, output_path="note_confidences",device='cuda'):
    ds = MultimodalWindowDataset(manifest_path, windows_dir)
    model = MultimodalFusionModel(device=device)
    model.load_state_dict(torch.load(fusion_checkpoint, map_location=device))
    model.to(device).eval()

    text_encoder = SentenceTransformer(text_encoder_model, device=device)
    fused_to_text_model = None
    if fused_to_text_proj_checkpoint is not None:
        fused_to_text_model = torch.nn.Linear(model.embed_dim, text_encoder.get_sentence_embedding_dimension()).to(device)
        fused_to_text_model.load_state_dict(torch.load(fused_to_text_proj_checkpoint, map_location=device))
        fused_to_text_model.to(device).eval()

    out = []
    for i,item in enumerate(tqdm(ds, desc="Calibrating notes")):
        notes = str(item['notes'].item())
        frames = item['frames'].unsqueeze(0).to(device)
        tele = item['telemetry'].unsqueeze(0).to(device)

        # fused embedding
        with torch.no_grad():
            fused_emb, _ = model(frames, tele, texts=None)
        
        lm_conf = 0.0
        consensus_conf = 0.0
        tele_conf = 0.0
       
        if notes!="":
            note_emb = text_encoder.encode(notes, convert_to_numpy=True)
            if note_emb.ndim==1:
                note_emb = note_emb.reshape(1,-1) # (1,D) 
        
            # compute cosine(fused_emb, note_emb) using trained small linear projector.
            if fused_to_text_model is not None:
                with torch.no_grad():
                    projected_fused = fused_to_text_model(fused_emb).cpu().numpy()
                # cosine similarity
                cos_sim = cosine_similarity(projected_fused, note_emb)
               
                lm_conf = float((cos_sim + 1.0)/2.0)  # map [-1,1] -> [0,1]
            
            consensus_conf = 0.5  # TODO placeholder if WE have multiple generated variants compute agreement
            
            tele_np = item['telemetry'].numpy()
            tele_conf = telemetry_conf_for_note(notes, tele_np)

        note_conf = alpha*lm_conf + beta*consensus_conf + gamma*tele_conf
        out.append({"id": item['meta']['id'], "note": notes, "note_conf": float(note_conf)})

    # save
    os.makedirs(output_path, exist_ok=True)
    output_file = Path(output_path) / "note_confidences.jsonl"
    with open(output_file,"w") as f:
        for row in out:
            f.write(json.dumps(row)+"\n")
    print(f"Wrote note confidences to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to the manifest.jsonl file")
    parser.add_argument("--windows_dir", type=str, required=True, help="Path to the directory containing window .npz files")
    parser.add_argument("--fusion_checkpoint", type=str, required=True, help="Path to the fusion model checkpoint")
    parser.add_argument("--text_encoder_model", type=str, default="all-MiniLM-L6-v2", help="SentenceTransformer text encoder model name")
    parser.add_argument("--fused_to_text_proj_checkpoint", type=str, default=None, help="Path to the fused to text projector checkpoint")
    parser.add_argument("--alpha", type=float, default=0.6, help="Weight for LM confidence")
    parser.add_argument("--beta", type=float, default=0.2, help="Weight for consensus confidence")
    parser.add_argument("--gamma", type=float, default=0.2, help="Weight for telemetry confidence")
    parser.add_argument("--output_path", type=str, default="note_confidences", help="Output directory for note confidences")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    compute_note_conf(args.manifest_path, args.windows_dir,
                    fusion_checkpoint=args.fusion_checkpoint,
                    text_encoder_model=args.text_encoder_model,
                    fused_to_text_proj_checkpoint=args.fused_to_text_proj_checkpoint,
                    alpha=args.alpha,
                    beta=args.beta,
                    gamma=args.gamma,
                    output_path=args.output_path,
                    device=args.device)
