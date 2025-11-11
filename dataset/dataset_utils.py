from torch.utils.data._utils.collate import default_collate

def safe_collate(batch):
    batch_out = {}
    for key in batch[0].keys():
        try:
            batch_out[key] = default_collate([b[key] for b in batch])
        except Exception:
            batch_out[key] = [b[key] for b in batch]
    return batch_out

