"""
Dataset Classes for ML Training.

PyTorch datasets for loading and preprocessing training data.
"""
import json
import random
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any, Callable
import logging

import torch
from torch.utils.data import Dataset, IterableDataset
import numpy as np

logger = logging.getLogger(__name__)


class DraftDataset(Dataset):
    """
    Dataset for draft win prediction training.
    
    Loads preprocessed match data with:
    - Champion picks for both teams
    - Role assignments
    - Match outcome
    - Optional context features
    """
    
    def __init__(
        self,
        data_path: str,
        champion_to_id: Optional[Dict[str, int]] = None,
        augment: bool = True,
        max_samples: Optional[int] = None
    ):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to JSON/JSONL data file
            champion_to_id: Mapping from champion name to ID
            augment: Whether to apply data augmentation
            max_samples: Maximum samples to load
        """
        self.data_path = Path(data_path)
        self.champion_to_id = champion_to_id or {}
        self.augment = augment
        
        self.samples = self._load_data(max_samples)
        logger.info(f"Loaded {len(self.samples)} samples from {data_path}")
    
    def _load_data(self, max_samples: Optional[int]) -> List[Dict]:
        """Load data from file."""
        samples = []
        
        if self.data_path.suffix == '.json':
            with open(self.data_path) as f:
                data = json.load(f)
                if isinstance(data, list):
                    samples = data
                else:
                    samples = data.get('matches', [])
        
        elif self.data_path.suffix == '.jsonl':
            with open(self.data_path) as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
        
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
        
        if max_samples:
            samples = samples[:max_samples]
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Apply augmentation (side swap)
        if self.augment and random.random() < 0.5:
            sample = self._swap_sides(sample)
        
        # Extract features
        blue_picks = self._get_champion_ids(sample['blue_picks'])
        red_picks = self._get_champion_ids(sample['red_picks'])
        
        blue_roles = self._get_role_ids(sample.get('blue_roles', []))
        red_roles = self._get_role_ids(sample.get('red_roles', []))
        
        winner = 1.0 if sample['winner'] == 'blue' else 0.0
        
        return {
            'blue_champion_ids': torch.tensor(blue_picks, dtype=torch.long),
            'red_champion_ids': torch.tensor(red_picks, dtype=torch.long),
            'blue_role_ids': torch.tensor(blue_roles, dtype=torch.long),
            'red_role_ids': torch.tensor(red_roles, dtype=torch.long),
            'label': torch.tensor(winner, dtype=torch.float32)
        }
    
    def _get_champion_ids(self, picks: List) -> List[int]:
        """Convert champion names to IDs."""
        ids = []
        for pick in picks:
            if isinstance(pick, int):
                ids.append(pick)
            elif isinstance(pick, str):
                ids.append(self.champion_to_id.get(pick, 0))
            elif isinstance(pick, dict):
                champ = pick.get('champion') or pick.get('champion_id')
                if isinstance(champ, int):
                    ids.append(champ)
                else:
                    ids.append(self.champion_to_id.get(champ, 0))
            else:
                ids.append(0)
        
        # Pad to 5 if needed
        while len(ids) < 5:
            ids.append(0)
        
        return ids[:5]
    
    def _get_role_ids(self, roles: List[str]) -> List[int]:
        """Convert role strings to IDs."""
        role_map = {'top': 1, 'jungle': 2, 'mid': 3, 'adc': 4, 'bot': 4, 'support': 5}
        ids = [role_map.get(r.lower() if isinstance(r, str) else '', 0) for r in roles]
        
        while len(ids) < 5:
            ids.append(0)
        
        return ids[:5]
    
    def _swap_sides(self, sample: Dict) -> Dict:
        """Swap blue and red sides (augmentation)."""
        return {
            'blue_picks': sample['red_picks'],
            'red_picks': sample['blue_picks'],
            'blue_roles': sample.get('red_roles', []),
            'red_roles': sample.get('blue_roles', []),
            'winner': 'blue' if sample['winner'] == 'red' else 'red'
        }


class SynergyPairDataset(Dataset):
    """
    Dataset for synergy prediction training.
    
    Contains champion pairs with synergy labels.
    """
    
    def __init__(
        self,
        data_path: str,
        num_negatives: int = 5,
        max_samples: Optional[int] = None
    ):
        self.num_negatives = num_negatives
        
        self.pairs = self._load_data(data_path, max_samples)
        self.all_champions = list(set(
            c for p in self.pairs for c in [p['champ_1'], p['champ_2']]
        ))
        
        logger.info(f"Loaded {len(self.pairs)} synergy pairs")
    
    def _load_data(self, data_path: str, max_samples: Optional[int]) -> List[Dict]:
        path = Path(data_path)
        pairs = []
        
        with open(path) as f:
            for line in f:
                if line.strip():
                    pairs.append(json.loads(line))
        
        if max_samples:
            pairs = pairs[:max_samples]
        
        return pairs
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pair = self.pairs[idx]
        
        champ_1 = pair['champ_1']
        champ_2 = pair['champ_2']
        synergy = pair['synergy_score']
        
        # Sample negatives (random champions)
        negatives = random.sample(
            [c for c in self.all_champions if c not in [champ_1, champ_2]],
            min(self.num_negatives, len(self.all_champions) - 2)
        )
        
        return {
            'champion_1_id': torch.tensor(champ_1, dtype=torch.long),
            'champion_2_id': torch.tensor(champ_2, dtype=torch.long),
            'negative_ids': torch.tensor(negatives, dtype=torch.long),
            'synergy_score': torch.tensor(synergy, dtype=torch.float32),
            'games_together': torch.tensor(pair.get('games', 0), dtype=torch.long)
        }


class CounterMatchupDataset(Dataset):
    """
    Dataset for counter prediction training.
    
    Contains lane matchup data with win rates.
    """
    
    def __init__(
        self,
        data_path: str,
        include_phases: bool = True,
        max_samples: Optional[int] = None
    ):
        self.include_phases = include_phases
        self.matchups = self._load_data(data_path, max_samples)
        
        logger.info(f"Loaded {len(self.matchups)} counter matchups")
    
    def _load_data(self, data_path: str, max_samples: Optional[int]) -> List[Dict]:
        path = Path(data_path)
        matchups = []
        
        with open(path) as f:
            for line in f:
                if line.strip():
                    matchups.append(json.loads(line))
        
        if max_samples:
            matchups = matchups[:max_samples]
        
        return matchups
    
    def __len__(self) -> int:
        return len(self.matchups)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        matchup = self.matchups[idx]
        
        role_map = {'top': 1, 'jungle': 2, 'mid': 3, 'adc': 4, 'bot': 4, 'support': 5}
        
        result = {
            'champion_id': torch.tensor(matchup['champion_id'], dtype=torch.long),
            'counter_id': torch.tensor(matchup['counter_id'], dtype=torch.long),
            'role_id': torch.tensor(
                role_map.get(matchup.get('role', '').lower(), 0),
                dtype=torch.long
            ),
            'counter_score': torch.tensor(
                matchup['counter_score'],
                dtype=torch.float32
            )
        }
        
        if self.include_phases and 'early_advantage' in matchup:
            result['early_advantage'] = torch.tensor(
                matchup['early_advantage'], dtype=torch.float32
            )
            result['mid_advantage'] = torch.tensor(
                matchup.get('mid_advantage', 0), dtype=torch.float32
            )
            result['late_advantage'] = torch.tensor(
                matchup.get('late_advantage', 0), dtype=torch.float32
            )
        
        return result


class DraftSequenceDataset(Dataset):
    """
    Dataset for autoregressive draft prediction.
    
    Contains full draft sequences in pick/ban order.
    """
    
    # Standard LoL draft order (blue = 1, red = 2)
    # Bans: B-R-B-R-B-R (x2 for second ban phase)
    # Picks: B-RR-BB-RR-BB-R
    DRAFT_ORDER = [
        ('ban', 1), ('ban', 2), ('ban', 1), ('ban', 2), ('ban', 1), ('ban', 2),
        ('pick', 1), ('pick', 2), ('pick', 2), ('pick', 1), ('pick', 1), ('pick', 2),
        ('ban', 2), ('ban', 1), ('ban', 2), ('ban', 1),
        ('pick', 2), ('pick', 1), ('pick', 1), ('pick', 2)
    ]
    
    def __init__(
        self,
        data_path: str,
        max_seq_len: int = 20,
        mask_prob: float = 0.15,
        max_samples: Optional[int] = None
    ):
        self.max_seq_len = max_seq_len
        self.mask_prob = mask_prob
        
        self.sequences = self._load_data(data_path, max_samples)
        logger.info(f"Loaded {len(self.sequences)} draft sequences")
    
    def _load_data(self, data_path: str, max_samples: Optional[int]) -> List[Dict]:
        path = Path(data_path)
        sequences = []
        
        with open(path) as f:
            for line in f:
                if line.strip():
                    sequences.append(json.loads(line))
        
        if max_samples:
            sequences = sequences[:max_samples]
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq = self.sequences[idx]
        
        # Build sequence
        champion_ids = []
        action_ids = []  # 1=blue_pick, 2=red_pick, 3=blue_ban, 4=red_ban
        
        bans = seq.get('bans', [])
        picks = seq.get('picks', [])
        
        ban_idx = 0
        pick_idx = 0
        
        for action_type, side in self.DRAFT_ORDER:
            if action_type == 'ban' and ban_idx < len(bans):
                champ_id = bans[ban_idx].get('champion_id', 0)
                champion_ids.append(champ_id)
                action_ids.append(3 if side == 1 else 4)  # blue_ban=3, red_ban=4
                ban_idx += 1
            elif action_type == 'pick' and pick_idx < len(picks):
                champ_id = picks[pick_idx].get('champion_id', 0)
                champion_ids.append(champ_id)
                action_ids.append(1 if side == 1 else 2)  # blue_pick=1, red_pick=2
                pick_idx += 1
            else:
                champion_ids.append(0)  # Padding
                action_ids.append(0)
        
        # Truncate/pad
        champion_ids = champion_ids[:self.max_seq_len]
        action_ids = action_ids[:self.max_seq_len]
        
        while len(champion_ids) < self.max_seq_len:
            champion_ids.append(0)
            action_ids.append(0)
        
        # Create targets (shifted for autoregressive)
        targets = champion_ids[1:] + [0]
        
        # Create mask for loss (only predict actual picks)
        loss_mask = [1 if a in [1, 2] else 0 for a in action_ids]
        
        return {
            'champion_ids': torch.tensor(champion_ids, dtype=torch.long),
            'action_ids': torch.tensor(action_ids, dtype=torch.long),
            'targets': torch.tensor(targets, dtype=torch.long),
            'loss_mask': torch.tensor(loss_mask, dtype=torch.float32),
            'winner': torch.tensor(
                1 if seq.get('winner') == 'blue' else 0,
                dtype=torch.float32
            )
        }


class EmbeddingContrastiveDataset(Dataset):
    """
    Dataset for contrastive learning of champion embeddings.
    
    Generates positive pairs (synergistic champions) and
    negative pairs (random or counter champions).
    """
    
    def __init__(
        self,
        synergy_data_path: str,
        counter_data_path: Optional[str] = None,
        num_negatives: int = 10,
        hard_negative_ratio: float = 0.3
    ):
        self.num_negatives = num_negatives
        self.hard_negative_ratio = hard_negative_ratio
        
        # Load synergies
        self.synergies = self._load_pairs(synergy_data_path)
        
        # Load counters as hard negatives
        self.counters = {}
        if counter_data_path:
            self.counters = self._load_counters(counter_data_path)
        
        # Build champion list
        self.all_champions = list(set(
            c for s in self.synergies for c in [s['champ_1'], s['champ_2']]
        ))
        
        logger.info(
            f"Loaded {len(self.synergies)} synergy pairs, "
            f"{len(self.counters)} counter relationships"
        )
    
    def _load_pairs(self, path: str) -> List[Dict]:
        pairs = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    if data.get('synergy_score', 0) > 0:  # Only positive synergies
                        pairs.append(data)
        return pairs
    
    def _load_counters(self, path: str) -> Dict[int, List[int]]:
        counters = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    if data.get('counter_score', 0) > 0.2:  # Strong counters
                        champ = data['champion_id']
                        counter = data['counter_id']
                        if champ not in counters:
                            counters[champ] = []
                        counters[champ].append(counter)
        return counters
    
    def __len__(self) -> int:
        return len(self.synergies)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        syn = self.synergies[idx]
        
        anchor = syn['champ_1']
        positive = syn['champ_2']
        
        # Sample negatives
        num_hard = int(self.num_negatives * self.hard_negative_ratio)
        num_random = self.num_negatives - num_hard
        
        negatives = []
        
        # Hard negatives from counters
        if anchor in self.counters:
            hard_negs = self.counters[anchor][:num_hard]
            negatives.extend(hard_negs)
        
        # Random negatives
        available = [
            c for c in self.all_champions 
            if c not in [anchor, positive] + negatives
        ]
        random_negs = random.sample(
            available,
            min(num_random, len(available))
        )
        negatives.extend(random_negs)
        
        # Pad if needed
        while len(negatives) < self.num_negatives:
            negatives.append(random.choice(self.all_champions))
        
        return {
            'anchor_id': torch.tensor(anchor, dtype=torch.long),
            'positive_id': torch.tensor(positive, dtype=torch.long),
            'negative_ids': torch.tensor(negatives, dtype=torch.long),
            'synergy_score': torch.tensor(
                syn.get('synergy_score', 0.5),
                dtype=torch.float32
            )
        }


def create_data_splits(
    data_path: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    output_dir: Optional[str] = None,
    seed: int = 42
) -> Tuple[str, str, str]:
    """
    Split data into train/val/test sets.
    
    Args:
        data_path: Path to full dataset
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        output_dir: Directory to save splits
        seed: Random seed
        
    Returns:
        Paths to train, val, test files
    """
    random.seed(seed)
    
    # Load all data
    path = Path(data_path)
    samples = []
    
    with open(path) as f:
        for line in f:
            if line.strip():
                samples.append(line)
    
    # Shuffle
    random.shuffle(samples)
    
    # Split
    n = len(samples)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_samples = samples[:train_end]
    val_samples = samples[train_end:val_end]
    test_samples = samples[val_end:]
    
    # Save
    output_dir = Path(output_dir or path.parent)
    base_name = path.stem
    
    train_path = output_dir / f"{base_name}_train.jsonl"
    val_path = output_dir / f"{base_name}_val.jsonl"
    test_path = output_dir / f"{base_name}_test.jsonl"
    
    for samples_list, out_path in [
        (train_samples, train_path),
        (val_samples, val_path),
        (test_samples, test_path)
    ]:
        with open(out_path, 'w') as f:
            for sample in samples_list:
                f.write(sample if sample.endswith('\n') else sample + '\n')
    
    logger.info(
        f"Split data into: "
        f"train={len(train_samples)}, "
        f"val={len(val_samples)}, "
        f"test={len(test_samples)}"
    )
    
    return str(train_path), str(val_path), str(test_path)
