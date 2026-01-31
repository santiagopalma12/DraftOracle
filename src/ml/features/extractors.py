"""
Feature Engineering for ML Models.

Extracts features from raw data for model training and inference.
"""
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from enum import Enum


class GamePhase(Enum):
    """Game phase enumeration."""
    EARLY = "early"    # 0-15 min
    MID = "mid"        # 15-25 min
    LATE = "late"      # 25+ min


@dataclass
class ChampionFeatures:
    """Features for a single champion."""
    champion_id: int
    role_id: int  # 1-5 for meta roles
    
    # Base stats (normalized)
    base_hp: float = 0.0
    base_armor: float = 0.0
    base_mr: float = 0.0
    base_ad: float = 0.0
    base_as: float = 0.0
    base_ms: float = 0.0
    hp_growth: float = 0.0
    armor_growth: float = 0.0
    ad_growth: float = 0.0
    
    # Meta features
    pick_rate: float = 0.0
    ban_rate: float = 0.0
    win_rate: float = 0.0
    tier_score: float = 0.5  # 0-1, higher is better
    
    # Tags (multi-hot encoded)
    tags: List[int] = field(default_factory=list)
    
    # Scaling indicators
    early_power: float = 0.5
    mid_power: float = 0.5
    late_power: float = 0.5
    
    def to_tensor(self) -> torch.Tensor:
        """Convert to tensor representation."""
        return torch.tensor([
            self.base_hp, self.base_armor, self.base_mr,
            self.base_ad, self.base_as, self.base_ms,
            self.hp_growth, self.armor_growth, self.ad_growth,
            self.pick_rate, self.ban_rate, self.win_rate, self.tier_score,
            self.early_power, self.mid_power, self.late_power
        ], dtype=torch.float32)


@dataclass
class PlayerFeatures:
    """Features for a player."""
    player_id: str
    
    # Recent performance
    recent_win_rate: float = 0.5
    games_last_30_days: int = 0
    avg_kda: float = 3.0
    avg_cs_per_min: float = 8.0
    avg_vision_score: float = 30.0
    
    # Champion pool
    pool_size: int = 10
    pool_diversity: float = 0.5  # Entropy of champion picks
    signature_champions: List[int] = field(default_factory=list)
    
    # Comfort scores for each champion
    champion_comfort: Dict[int, float] = field(default_factory=dict)
    
    def get_comfort(self, champion_id: int) -> float:
        """Get comfort score for a champion."""
        return self.champion_comfort.get(champion_id, 0.3)
    
    def to_tensor(self) -> torch.Tensor:
        """Convert to tensor representation."""
        return torch.tensor([
            self.recent_win_rate,
            min(self.games_last_30_days / 50, 1.0),
            min(self.avg_kda / 10, 1.0),
            min(self.avg_cs_per_min / 12, 1.0),
            min(self.avg_vision_score / 60, 1.0),
            min(self.pool_size / 20, 1.0),
            self.pool_diversity
        ], dtype=torch.float32)


@dataclass  
class MatchupFeatures:
    """Features for a lane matchup."""
    champion_id: int
    opponent_id: int
    role: int
    
    # Win rate in this matchup
    matchup_win_rate: float = 0.5
    games_in_matchup: int = 0
    
    # Lane stats
    avg_gold_diff_at_15: float = 0.0
    avg_cs_diff_at_15: float = 0.0
    avg_xp_diff_at_15: float = 0.0
    
    # Kill pressure
    solo_kill_rate: float = 0.0
    death_rate: float = 0.0
    
    # Roaming/Impact
    roam_rate: float = 0.0
    first_blood_rate: float = 0.0
    
    def to_tensor(self) -> torch.Tensor:
        """Convert to tensor representation."""
        return torch.tensor([
            self.matchup_win_rate,
            min(self.games_in_matchup / 100, 1.0),
            self.avg_gold_diff_at_15 / 2000,  # Normalize to ~[-1, 1]
            self.avg_cs_diff_at_15 / 30,
            self.avg_xp_diff_at_15 / 500,
            self.solo_kill_rate,
            self.death_rate,
            self.roam_rate,
            self.first_blood_rate
        ], dtype=torch.float32)


class FeatureExtractor:
    """
    Extracts and processes features for ML models.
    
    Handles:
    - Champion features (stats, meta, tags)
    - Player features (performance, pools)
    - Matchup features (lane statistics)
    - Team composition features
    """
    
    # Role encoding
    ROLE_MAP = {
        "top": 1, "jungle": 2, "mid": 3, "adc": 4, "bot": 4, "support": 5
    }
    
    # Tag encoding
    TAG_MAP = {
        "Fighter": 0, "Tank": 1, "Mage": 2, "Assassin": 3,
        "Marksman": 4, "Support": 5, "Bruiser": 6, "Juggernaut": 7,
        "Enchanter": 8, "Diver": 9, "Burst": 10, "Control": 11
    }
    
    def __init__(
        self,
        champion_data: Optional[Dict] = None,
        meta_data: Optional[Dict] = None,
        normalize_stats: bool = True
    ):
        """
        Initialize feature extractor.
        
        Args:
            champion_data: Static champion information
            meta_data: Current meta statistics
            normalize_stats: Whether to normalize numerical features
        """
        self.champion_data = champion_data or {}
        self.meta_data = meta_data or {}
        self.normalize_stats = normalize_stats
        
        # Normalization parameters (will be fitted from data)
        self.stat_means: Dict[str, float] = {}
        self.stat_stds: Dict[str, float] = {}
    
    def extract_champion_features(
        self,
        champion_id: int,
        role: str,
        patch_meta: Optional[Dict] = None
    ) -> ChampionFeatures:
        """
        Extract features for a champion.
        
        Args:
            champion_id: Champion database ID
            role: Role string
            patch_meta: Current patch meta data
            
        Returns:
            ChampionFeatures object
        """
        role_id = self.ROLE_MAP.get(role.lower(), 0)
        
        # Get champion data
        champ_data = self.champion_data.get(champion_id, {})
        stats = champ_data.get('stats', {})
        tags = champ_data.get('tags', [])
        
        # Get meta data
        meta = patch_meta or self.meta_data.get(champion_id, {})
        
        features = ChampionFeatures(
            champion_id=champion_id,
            role_id=role_id,
            base_hp=self._normalize('hp', stats.get('hp', 600)),
            base_armor=self._normalize('armor', stats.get('armor', 30)),
            base_mr=self._normalize('mr', stats.get('spellblock', 30)),
            base_ad=self._normalize('ad', stats.get('attackdamage', 60)),
            base_as=self._normalize('as', stats.get('attackspeed', 0.65)),
            base_ms=self._normalize('ms', stats.get('movespeed', 335)),
            hp_growth=stats.get('hpperlevel', 90) / 100,
            armor_growth=stats.get('armorperlevel', 4) / 5,
            ad_growth=stats.get('attackdamageperlevel', 3) / 4,
            pick_rate=meta.get('pick_rate', 0.05),
            ban_rate=meta.get('ban_rate', 0.05),
            win_rate=meta.get('win_rate', 0.50),
            tier_score=self._tier_to_score(meta.get('tier', 'B')),
            tags=[self.TAG_MAP.get(tag, 0) for tag in tags],
            early_power=self._estimate_power_curve(champ_data, 'early'),
            mid_power=self._estimate_power_curve(champ_data, 'mid'),
            late_power=self._estimate_power_curve(champ_data, 'late')
        )
        
        return features
    
    def extract_team_features(
        self,
        champion_ids: List[int],
        roles: List[str]
    ) -> torch.Tensor:
        """
        Extract features for a team composition.
        
        Args:
            champion_ids: List of 5 champion IDs
            roles: List of 5 role strings
            
        Returns:
            Team feature tensor [feature_dim]
        """
        team_features = []
        
        for champ_id, role in zip(champion_ids, roles):
            champ_feat = self.extract_champion_features(champ_id, role)
            team_features.append(champ_feat.to_tensor())
        
        stacked = torch.stack(team_features)  # [5, feat_dim]
        
        # Aggregate statistics
        team_mean = stacked.mean(dim=0)
        team_std = stacked.std(dim=0)
        team_max = stacked.max(dim=0).values
        team_min = stacked.min(dim=0).values
        
        return torch.cat([team_mean, team_std, team_max, team_min])
    
    def extract_draft_sequence_features(
        self,
        picks: List[Tuple[int, str, str]],  # (champ_id, role, side)
        bans: List[Tuple[int, str]]  # (champ_id, side)
    ) -> Dict[str, torch.Tensor]:
        """
        Extract features from a draft sequence.
        
        Args:
            picks: List of (champion_id, role, side) tuples
            bans: List of (champion_id, side) tuples
            
        Returns:
            Dictionary with sequence tensors
        """
        # Champion IDs
        pick_ids = torch.tensor([p[0] for p in picks], dtype=torch.long)
        ban_ids = torch.tensor([b[0] for b in bans], dtype=torch.long)
        
        # Sides (1=blue, 2=red)
        pick_sides = torch.tensor(
            [1 if p[2] == 'blue' else 2 for p in picks],
            dtype=torch.long
        )
        ban_sides = torch.tensor(
            [1 if b[1] == 'blue' else 2 for b in bans],
            dtype=torch.long
        )
        
        # Roles
        pick_roles = torch.tensor(
            [self.ROLE_MAP.get(p[1].lower(), 0) for p in picks],
            dtype=torch.long
        )
        
        # Action types (1=blue_pick, 2=red_pick, 3=blue_ban, 4=red_ban)
        pick_actions = pick_sides  # 1 or 2
        ban_actions = ban_sides + 2  # 3 or 4
        
        return {
            'pick_ids': pick_ids,
            'ban_ids': ban_ids,
            'pick_sides': pick_sides,
            'ban_sides': ban_sides,
            'pick_roles': pick_roles,
            'pick_actions': pick_actions,
            'ban_actions': ban_actions
        }
    
    def extract_meta_features(
        self,
        patch_version: str,
        champion_ids: List[int]
    ) -> torch.Tensor:
        """
        Extract current meta features for champions.
        
        Args:
            patch_version: Current patch
            champion_ids: Champions to get meta for
            
        Returns:
            Meta feature tensor [len(champion_ids), meta_dim]
        """
        features = []
        
        for champ_id in champion_ids:
            meta = self.meta_data.get(champ_id, {})
            
            feat = torch.tensor([
                meta.get('pick_rate', 0.05),
                meta.get('ban_rate', 0.05),
                meta.get('win_rate', 0.50),
                self._tier_to_score(meta.get('tier', 'B')),
                meta.get('games_played', 100) / 1000,
                meta.get('avg_kda', 3.0) / 10,
                meta.get('avg_damage_share', 0.2),
                meta.get('avg_gold_share', 0.2),
                meta.get('first_pick_rate', 0.1),
                meta.get('blind_pick_wr', 0.5)
            ], dtype=torch.float32)
            
            features.append(feat)
        
        return torch.stack(features)
    
    def create_training_sample(
        self,
        blue_champs: List[int],
        red_champs: List[int],
        blue_roles: List[str],
        red_roles: List[str],
        winner: str,
        patch_meta: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Create a complete training sample from match data.
        
        Args:
            blue_champs: Blue team champion IDs
            red_champs: Red team champion IDs
            blue_roles: Blue team roles
            red_roles: Red team roles
            winner: 'blue' or 'red'
            patch_meta: Meta data for the patch
            
        Returns:
            Dictionary with all feature tensors
        """
        # Champion IDs
        blue_ids = torch.tensor(blue_champs, dtype=torch.long)
        red_ids = torch.tensor(red_champs, dtype=torch.long)
        
        # Role IDs
        blue_role_ids = torch.tensor(
            [self.ROLE_MAP.get(r.lower(), 0) for r in blue_roles],
            dtype=torch.long
        )
        red_role_ids = torch.tensor(
            [self.ROLE_MAP.get(r.lower(), 0) for r in red_roles],
            dtype=torch.long
        )
        
        # Team features
        blue_team_feat = self.extract_team_features(blue_champs, blue_roles)
        red_team_feat = self.extract_team_features(red_champs, red_roles)
        
        # Meta features
        all_champs = blue_champs + red_champs
        meta_feat = self.extract_meta_features("", all_champs)
        
        # Label
        label = torch.tensor(1 if winner == 'blue' else 0, dtype=torch.float32)
        
        return {
            'blue_champion_ids': blue_ids,
            'red_champion_ids': red_ids,
            'blue_role_ids': blue_role_ids,
            'red_role_ids': red_role_ids,
            'blue_team_features': blue_team_feat,
            'red_team_features': red_team_feat,
            'meta_features': meta_feat,
            'label': label
        }
    
    def _normalize(self, stat_name: str, value: float) -> float:
        """Normalize a stat value."""
        if not self.normalize_stats:
            return value
        
        # Default normalization ranges
        ranges = {
            'hp': (400, 800),
            'armor': (15, 50),
            'mr': (25, 45),
            'ad': (45, 80),
            'as': (0.55, 0.75),
            'ms': (325, 355)
        }
        
        if stat_name in ranges:
            min_val, max_val = ranges[stat_name]
            return (value - min_val) / (max_val - min_val)
        
        return value
    
    def _tier_to_score(self, tier: str) -> float:
        """Convert tier label to numeric score."""
        tier_scores = {
            'S+': 1.0, 'S': 0.9, 'A': 0.75, 'B': 0.5, 'C': 0.35, 'D': 0.2, 'F': 0.1
        }
        return tier_scores.get(tier.upper(), 0.5)
    
    def _estimate_power_curve(
        self,
        champ_data: Dict,
        phase: str
    ) -> float:
        """Estimate champion power at a game phase."""
        # This would use actual data/heuristics
        # Simplified version based on scaling
        stats = champ_data.get('stats', {})
        
        # Early game champions have high base stats
        # Late game champions have high scaling
        
        base_power = (
            stats.get('attackdamage', 60) / 70 * 0.3 +
            stats.get('hp', 600) / 650 * 0.3 +
            stats.get('movespeed', 335) / 345 * 0.2 +
            stats.get('armor', 30) / 40 * 0.2
        )
        
        scaling_power = (
            stats.get('attackdamageperlevel', 3) / 4 * 0.4 +
            stats.get('hpperlevel', 90) / 100 * 0.3 +
            stats.get('armorperlevel', 4) / 5 * 0.3
        )
        
        if phase == 'early':
            return min(1.0, base_power * 1.2 - scaling_power * 0.3)
        elif phase == 'mid':
            return min(1.0, base_power * 0.5 + scaling_power * 0.5)
        else:  # late
            return min(1.0, base_power * 0.3 + scaling_power * 1.2)


class DataCollator:
    """
    Collates batches of training data for ML models.
    """
    
    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id
    
    def __call__(
        self,
        samples: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of samples.
        
        Args:
            samples: List of sample dictionaries
            
        Returns:
            Batched dictionary
        """
        batch = {}
        
        for key in samples[0].keys():
            values = [s[key] for s in samples]
            
            if values[0].dim() == 0:
                # Scalar values
                batch[key] = torch.stack(values)
            else:
                # Sequences/tensors - pad if needed
                max_len = max(v.size(0) for v in values)
                
                if all(v.size(0) == max_len for v in values):
                    batch[key] = torch.stack(values)
                else:
                    # Pad sequences
                    padded = []
                    for v in values:
                        if v.size(0) < max_len:
                            padding = torch.full(
                                (max_len - v.size(0), *v.shape[1:]),
                                self.pad_token_id,
                                dtype=v.dtype
                            )
                            v = torch.cat([v, padding])
                        padded.append(v)
                    batch[key] = torch.stack(padded)
        
        return batch
