# train_tag_generator.py
import torch, numpy as np
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
from transformers import T5ForConditionalGeneration, T5Tokenizer
import json
import sys
import os
import argparse
from tqdm import tqdm
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))  # to import from model/ and dataset/
from dataset.build_dataset import MultimodalWindowDataset
from model.fusion_model import MultimodalFusionModel
from dataset.dataset_utils import safe_collate

        
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class EventTagGenerator(nn.Module):
    """
    Prefix-tuning for multi-sentence event description generation.
    """
    def __init__(self,
                 fusion_dim=512,
                 lm_name="google-bert/bert-base-cased",
                 prefix_len=12,
                 hidden_dim=1024,
                 max_new_tokens=128,
                 device="cuda"):
        super().__init__()

        self.device = device

        # Encoder-decoder LM is easier to train
        self.tokenizer = AutoTokenizer.from_pretrained(lm_name)
        self.lm = AutoModelForCausalLM.from_pretrained(lm_name).to(device)

        self.prefix_len = prefix_len
        self.max_new_tokens = max_new_tokens
        self.hidden_size = self.lm.config.hidden_size

        # Learnable prefix mapping
        self.prefix_mapper = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, prefix_len * self.hidden_size)
        )

        # Freeze LM (only prefix_mapper is trained)
        for p in self.lm.parameters():
            p.requires_grad = False

        self.to(device)

    def encode_prefix(self, fused_z):
        """
        fused_z: (B, D)
        Returns prefix embeddings (B, prefix_len, hidden_size)
        """
        B = fused_z.shape[0]
        pe = self.prefix_mapper(fused_z)                           # (B, P*H)
        pe = pe.view(B, self.prefix_len, self.hidden_size)         # (B, P, H)
        return pe

    def forward(self, fused_z, target_texts):
        """
        Training forward pass (teacher forcing).
        fused_z:        (B, D)
        target_texts:   list of strings
        """
        B = fused_z.shape[0]

        # Encode target texts
        tokenized = self.tokenizer(
            target_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        prefix = self.encode_prefix(fused_z)           # (B, P, H)

        # Get input embeddings (decoder side)
        inputs_embeds = self.lm.get_input_embeddings()(tokenized.input_ids)

        # Prepend prefix tokens
        inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)

        # Adjust attention mask
        prefix_mask = torch.ones(B, self.prefix_len).to(self.device)
        attn_mask = torch.cat([prefix_mask, tokenized.attention_mask], dim=1)

        # labels must match the length of inputs_embeds
        pad_labels = torch.full(
            (B, self.prefix_len),
            -100,                      # ignore_index for cross-entropy
            device=self.device,
            dtype=tokenized.input_ids.dtype
        )

        full_labels = torch.cat([pad_labels, tokenized.input_ids], dim=1)


        # Compute loss
        outputs = self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            labels=full_labels
        )

        return outputs.loss

    @torch.no_grad()
    def generate(self, fused_z):
        """
        Inference mode.
        Returns multi-sentence event descriptions.
        """
        prefix = self.encode_prefix(fused_z)
        B = prefix.size(0)

        prompt = ["Event description: "] * B
        tok = self.tokenizer(prompt, return_tensors="pt", padding=True).to(self.device)
        lm_emb = self.lm.get_input_embeddings()(tok.input_ids)

        # Prepend prefix embeddings
        full_emb = torch.cat([prefix, lm_emb], dim=1)

        gen_ids = self.lm.generate(
            inputs_embeds=full_emb,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            top_p=0.92,
            temperature=0.7
        )

        # Remove prefix + prompt tokens
        decoded = []
        for i in range(B):
            txt = self.tokenizer.decode(gen_ids[i], skip_special_tokens=True)
            decoded.append(txt)

        return decoded


class PrefixTagger(torch.nn.Module):
    def __init__(self, fusion_dim=512, model_name="t5-small", n_prefix=10, device='cuda'):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name)
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.n_prefix = n_prefix
        self.d_model = self.t5.config.d_model
        # mapper from fusion dim to prefix tokens
        self.mapper = torch.nn.Sequential(
            torch.nn.Linear(fusion_dim, fusion_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(fusion_dim, self.n_prefix * self.d_model)
        )
        # freeze T5 optionally
        for p in self.t5.parameters():
            p.requires_grad = False
        # train mapper only
        self.device = device
        self.to(device)

    def forward(self, fused_z, target_texts=None):
        # fused_z: (B, fusion_dim)
        B = fused_z.shape[0]
        prefix = self.mapper(fused_z)  # (B, n_prefix*d_model)
        prefix = prefix.view(B, self.n_prefix, self.d_model)  # (B, n_prefix, d)
        # prepare prompt tokens
        input_texts = ["generate tag:"] * B
        tokenized = self.tokenizer(input_texts, return_tensors="pt", padding=True).to(self.device)
        inputs_embeds = self.t5.get_input_embeddings()(tokenized.input_ids)  # (B, L, d)
        # prepend prefix embeddings
        inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)
        attn_mask = torch.cat([torch.ones(B, self.n_prefix).to(self.device), tokenized.attention_mask], dim=1)
        if target_texts is not None:
            labels = self.tokenizer(target_texts, return_tensors="pt", padding=True).input_ids.to(self.device)
            outputs = self.t5(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
            return outputs
        else:
            # generation
            return self.t5.generate(inputs_embeds=inputs_embeds, attention_mask=attn_mask, max_new_tokens=16)

def train_prefix_tagger(manifest, windows_dir, note_conf_file="note_confidences.jsonl",
                        fusion_ckpt="fusion_selfsup.pt", epochs=10, batch_size=32, device='cuda', lr=1e-4, output_path=None):
    # load note confidences
    conf = {}
    with open(note_conf_file) as f:
        for l in f:
            obj = json.loads(l)
            conf[obj['id']] = obj['note_conf']
    ds = MultimodalWindowDataset(manifest, windows_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=8,collate_fn=safe_collate)
    fusion = MultimodalFusionModel(device=device)
    fusion.load_state_dict(torch.load(fusion_ckpt, map_location=device))
    fusion.to(device).eval()
    tagger = PrefixTagger(fusion_dim=fusion.embed_dim, device=device)
    opt = torch.optim.AdamW(tagger.mapper.parameters(), lr=lr)

    for epoch in tqdm(range(epochs), desc="Prefix Tagger Training"):
        tagger.train()
        total_loss = 0.0
        total_w = 0.0
        for batch in loader:
            # build fused z
            frames = batch['frames'].to(device)
            tele = batch['telemetry'].to(device)
            ids = [m for m in batch['meta']['id']]
            notes = batch['notes']
            
            # filter out empty notes for supervised target; you can also use pseudo-labels later
            has_note_mask = [i for i,n in enumerate(notes) if n!=""]
            if len(has_note_mask)==0:
                continue
            # create tensors for those indices
            frames_sel = frames[has_note_mask]
            tele_sel = tele[has_note_mask]

            notes_sel = [str(notes[i].item()) for i in has_note_mask]
            ids_sel = [ids[i] for i in has_note_mask]
            with torch.no_grad():
                fused_z, _ = fusion(frames_sel, tele_sel, texts=None)  # (Bsel, d)
            # compute weights
            weights = torch.tensor([conf.get(iid, 0.2) for iid in ids_sel], dtype=torch.float32).to(device)
            outs = tagger(fused_z, target_texts=notes_sel)
            # outs.loss is mean per token; convert to per-sample average using outputs.logits? simpler: approximate and weight by weights
            loss = outs.loss
            # weight the batch loss by mean(weights)
            wmean = weights.mean().clamp(min=1e-6)
            weighted_loss = loss * wmean
            opt.zero_grad()
            weighted_loss.backward()
            opt.step()
            total_loss += float(weighted_loss.item())
            total_w += float(wmean)
        print(f"Epoch {epoch+1} weighted loss {total_loss/(total_w+1e-9):.4f}")
    
    if output_path is not None:
        os.makedirs(output_path, exist_ok=True)
        torch.save(tagger.state_dict(), f"{output_path}/prefix_tagger.pt")
        print(f"Saved {output_path}/prefix_tagger.pt")
    else:
        torch.save(tagger.state_dict(), "prefix_tagger.pt")
    print("Saved prefix_tagger.pt")


def train_event_tagger(
    manifest,
    windows_dir,
    note_conf_file="note_confidences.jsonl",
    fusion_ckpt="fusion_selfsup.pt",
    epochs=10,
    batch_size=16,
    device='cuda',
    lr=1e-4,
    output_path="prefix_tagger.pt"
):
    # Load confidence file
    conf = {}
    with open(note_conf_file) as f:
        for l in f:
            o = json.loads(l)
            conf[o['id']] = o['note_conf']

    # Dataset + loader
    ds = MultimodalWindowDataset(manifest, windows_dir)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        collate_fn=safe_collate
    )

    # Load pretrained fusion model
    fusion = MultimodalFusionModel(device=device)
    fusion.load_state_dict(torch.load(fusion_ckpt, map_location=device))
    fusion.to(device).eval()

    # Event Tag Generator (prefix-tuned LM)
    tagger = EventTagGenerator(
        fusion_dim=fusion.embed_dim,
        lm_name="google-bert/bert-base-cased",
        prefix_len=12,
        hidden_dim=1024,
        device=device
    )

    # Optimizer → only trains prefix mapper
    opt = torch.optim.AdamW(
        list(tagger.prefix_mapper.parameters()),
        lr=lr,
        weight_decay=1e-4
    )

    for epoch in range(epochs):
        tagger.train()
        total_loss = 0
        steps = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch in pbar:
            frames = batch['frames'].to(device)
            tele = batch['telemetry'].to(device)
            notes = batch['notes']
            ids = [m for m in batch['meta']['id']]

            # Filter clips that *have* human notes; you can also use pseudo-labels later
            has_note_mask = [i for i,n in enumerate(notes) if n!=""]
            if len(has_note_mask)==0:
                continue
            
            frames = frames[has_note_mask]
            tele = tele[has_note_mask]
            notes_sel = [str(notes[i].item()) for i in has_note_mask]
            ids_sel = [ids[i] for i in has_note_mask]
            
            # Filter by note confidence if available (optional)
            weights = torch.tensor(
                [conf.get(str(x), 1.0) for x in ids_sel],
                device=device
            )

            with torch.no_grad():
                fused_z, _ = fusion(frames, tele, texts=None)

            # Forward pass
            loss = tagger(fused_z, notes_sel)
            weighted_loss = (loss * weights.mean())  # optional

            opt.zero_grad()
            weighted_loss.backward()
            opt.step()

            total_loss += float(loss.item())
            steps += 1

        print(f"Epoch {epoch+1} loss: {total_loss:.4f}, avg per step: {total_loss/(steps+1e-9):.4f}")


    if output_path is not None:
        os.makedirs(output_path, exist_ok=True)
        torch.save(tagger.state_dict(), f"{output_path}/event_tagger.pt")
        print(f"Saved {output_path}/event_tagger.pt")
    else:
        torch.save(tagger.state_dict(), "event_tagger.pt")    
        print("Saved event_tagger.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to the manifest.jsonl file")
    parser.add_argument("--windows_dir", type=str, required=True, help="Path to the directory containing window .npz files")
    parser.add_argument("--fusion_checkpoint", type=str, required=True, help="Path to the fusion model checkpoint")
    parser.add_argument("--note_conf_file", type=str, required=True, help="Path to the note confidence file")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_path", type=str, default=None, help="Directory to save the trained event tagger")
    args = parser.parse_args()
    train_event_tagger(args.manifest_path, args.windows_dir,
                    fusion_ckpt=args.fusion_checkpoint,
                    note_conf_file=args.note_conf_file,
                    epochs=args.epochs,
                    lr=args.lr,
                    device=args.device,
                    output_path=args.output_path)