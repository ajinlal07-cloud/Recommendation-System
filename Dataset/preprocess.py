import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class RecommendationDataset(Dataset):
    """
    PyTorch Dataset providing user behavioural sequences, contextual signals,
    positive target items, negative sampled items, and contextual perturbations.
    """
    def __init__(self, user_sequences, num_items, max_seq_len=20, is_train=True):
        self.user_sequences = user_sequences
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.is_train = is_train

    def __len__(self):
        return len(self.user_sequences)

    def __getitem__(self, idx):
        item_seq, time_seq, device_seq, hour_sin_seq, hour_cos_seq, target_item, target_time, target_device, target_hour = self.user_sequences[idx]

        # Truncate or pad sequence to max_seq_len
        seq_len = len(item_seq)
        if seq_len > self.max_seq_len:
            item_seq = item_seq[-self.max_seq_len:]
            time_seq = time_seq[-self.max_seq_len:]
            device_seq = device_seq[-self.max_seq_len:]
            hour_sin_seq = hour_sin_seq[-self.max_seq_len:]
            hour_cos_seq = hour_cos_seq[-self.max_seq_len:]
        else:
            pad_len = self.max_seq_len - seq_len
            item_seq = [0] * pad_len + item_seq
            time_seq = [0.0] * pad_len + time_seq
            device_seq = [0] * pad_len + device_seq
            hour_sin_seq = [0.0] * pad_len + hour_sin_seq
            hour_cos_seq = [0.0] * pad_len + hour_cos_seq

        # If target_item is a list/set (multi-item test set), pick first as primary target for tensors
        if isinstance(target_item, (list, set, tuple)):
            rel_items_list = list(target_item)
            primary_target = rel_items_list[0] if len(rel_items_list) > 0 else 1
        else:
            primary_target = target_item
            rel_items_list = [target_item]

        # Negative sampling for BPR Loss
        neg_item = np.random.randint(1, self.num_items)
        while neg_item in rel_items_list:
            neg_item = np.random.randint(1, self.num_items)

        # Context vector: [device, hour_sin, hour_cos]
        context = np.array([float(target_device), float(target_hour[0]), float(target_hour[1])], dtype=np.float32)
        
        # Perturbed context vector c' = c + noise (Section 3.6 Eq. 26)
        noise = np.random.normal(0, 0.05, size=context.shape).astype(np.float32)
        perturbed_context = context + noise

        return {
            "item_seq": torch.tensor(item_seq, dtype=torch.long),
            "time_seq": torch.tensor(time_seq, dtype=torch.float32),
            "device_seq": torch.tensor(device_seq, dtype=torch.long),
            "context": torch.tensor(context, dtype=torch.float32),
            "perturbed_context": torch.tensor(perturbed_context, dtype=torch.float32),
            "target_pos": torch.tensor(primary_target, dtype=torch.long),
            "target_neg": torch.tensor(neg_item, dtype=torch.long),
            "target_time": torch.tensor(target_time, dtype=torch.float32),
            "rel_items": rel_items_list,
        }


def collate_test_batch(batch):
    """Custom collate function that preserves the rel_items list."""
    item_seq = torch.stack([b["item_seq"] for b in batch])
    time_seq = torch.stack([b["time_seq"] for b in batch])
    device_seq = torch.stack([b["device_seq"] for b in batch])
    context = torch.stack([b["context"] for b in batch])
    perturbed_context = torch.stack([b["perturbed_context"] for b in batch])
    target_pos = torch.stack([b["target_pos"] for b in batch])
    target_neg = torch.stack([b["target_neg"] for b in batch])
    target_time = torch.stack([b["target_time"] for b in batch])
    rel_items = [b["rel_items"] for b in batch]

    return {
        "item_seq": item_seq,
        "time_seq": time_seq,
        "device_seq": device_seq,
        "context": context,
        "perturbed_context": perturbed_context,
        "target_pos": target_pos,
        "target_neg": target_neg,
        "target_time": target_time,
        "rel_items": rel_items,
    }


def build_dataloaders(ratings_df, num_items, max_seq_len=20, batch_size=128, num_workers=0):
    """
    Groups interactions chronologically per user, performs 80/10/10 split,
    and returns train, val, and test DataLoaders.
    """
    ratings_df = ratings_df.sort_values(by=["user_idx", "timestamp"])

    train_data = []
    val_data = []
    test_data = []

    grouped = ratings_df.groupby("user_idx")

    for user_id, group in grouped:
        items = group["item_idx"].tolist()
        times = group["timestamp"].tolist()
        devices = group["device"].tolist()
        hour_sins = group["hour_sin"].tolist()
        hour_coss = group["hour_cos"].tolist()

        n = len(items)
        if n < 4:
            continue

        train_cutoff = int(n * 0.8)
        val_cutoff = int(n * 0.9)

        if train_cutoff < 1:
            train_cutoff = 1
        if val_cutoff <= train_cutoff:
            val_cutoff = min(train_cutoff + 1, n - 1)

        # Train sequence up to train_cutoff
        for i in range(1, train_cutoff):
            train_data.append((
                items[:i],
                times[:i],
                devices[:i],
                hour_sins[:i],
                hour_coss[:i],
                items[i],
                times[i],
                devices[i],
                (hour_sins[i], hour_coss[i])
            ))

        # Val instance
        if val_cutoff > train_cutoff:
            val_data.append((
                items[:train_cutoff],
                times[:train_cutoff],
                devices[:train_cutoff],
                hour_sins[:train_cutoff],
                hour_coss[:train_cutoff],
                items[train_cutoff:val_cutoff],
                times[train_cutoff],
                devices[train_cutoff],
                (hour_sins[train_cutoff], hour_coss[train_cutoff])
            ))

        # Test instance: history up to val_cutoff, ground truth is remaining 10% (Rel_u)
        test_data.append((
            items[:val_cutoff],
            times[:val_cutoff],
            devices[:val_cutoff],
            hour_sins[:val_cutoff],
            hour_coss[:val_cutoff],
            items[val_cutoff:], # Multi-item ground truth test set Rel_u (Section 4.1.3)
            times[val_cutoff],
            devices[val_cutoff],
            (hour_sins[val_cutoff], hour_coss[val_cutoff])
        ))

    train_dataset = RecommendationDataset(train_data, num_items, max_seq_len, is_train=True)
    val_dataset = RecommendationDataset(val_data, num_items, max_seq_len, is_train=False)
    test_dataset = RecommendationDataset(test_data, num_items, max_seq_len, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_test_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_test_batch)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_test_batch)

    return train_loader, val_loader, test_loader
