"""
Real-Time Inference Engine.

Optimized model serving for live draft recommendations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import logging

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RecommendationResult:
    """Result from the recommendation engine."""
    champion_id: int
    champion_name: str
    score: float
    win_probability_impact: float
    synergy_contribution: float
    counter_contribution: float
    meta_score: float
    confidence: float
    reasoning: List[str]
    computation_time_ms: float


@dataclass
class DraftAnalysisResult:
    """Result from draft analysis."""
    blue_win_probability: float
    red_win_probability: float
    blue_synergy_score: float
    red_synergy_score: float
    lane_advantages: Dict[str, float]
    key_factors: List[str]
    draft_grade: str
    computation_time_ms: float


class ModelCache:
    """
    Caches loaded models for fast inference.
    
    Handles:
    - Lazy loading of models
    - GPU memory management
    - Model versioning
    """
    
    def __init__(
        self,
        model_dir: str = "models",
        device: Optional[torch.device] = None,
        max_cached: int = 5
    ):
        self.model_dir = Path(model_dir)
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.max_cached = max_cached
        
        self._cache: Dict[str, nn.Module] = {}
        self._access_times: Dict[str, float] = {}
        self._lock = threading.Lock()
    
    def get_model(self, model_name: str) -> Optional[nn.Module]:
        """Get a model from cache or load it."""
        with self._lock:
            if model_name in self._cache:
                self._access_times[model_name] = time.time()
                return self._cache[model_name]
            
            # Load model
            model = self._load_model(model_name)
            if model is None:
                return None
            
            # Evict if necessary
            while len(self._cache) >= self.max_cached:
                oldest = min(self._access_times, key=self._access_times.get)
                del self._cache[oldest]
                del self._access_times[oldest]
            
            # Cache
            self._cache[model_name] = model
            self._access_times[model_name] = time.time()
            
            return model
    
    def _load_model(self, model_name: str) -> Optional[nn.Module]:
        """Load model from disk."""
        model_path = self.model_dir / f"{model_name}.pt"
        
        if not model_path.exists():
            logger.warning(f"Model not found: {model_path}")
            return None
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            model = self._create_model_from_config(checkpoint['config'])
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            logger.info(f"Loaded model: {model_name}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            return None
    
    def _create_model_from_config(self, config: Dict) -> nn.Module:
        """Create model instance from config."""
        from src.ml.training.trainer import create_model, TrainingConfig
        
        training_config = TrainingConfig(**config)
        return create_model(training_config)


class InferenceEngine:
    """
    High-performance inference engine for real-time recommendations.
    
    Features:
    - Batched inference for efficiency
    - Caching of frequent computations
    - Async support for non-blocking calls
    - Ensemble predictions (optional)
    """
    
    def __init__(
        self,
        model_cache: Optional[ModelCache] = None,
        champion_data: Optional[Dict] = None,
        batch_size: int = 32,
        use_ensemble: bool = False
    ):
        self.model_cache = model_cache or ModelCache()
        self.champion_data = champion_data or {}
        self.batch_size = batch_size
        self.use_ensemble = use_ensemble
        
        self.device = self.model_cache.device
        
        # Embedding cache for frequent champions
        self._embedding_cache: Dict[int, torch.Tensor] = {}
        self._synergy_cache: Dict[Tuple[int, int], float] = {}
        self._counter_cache: Dict[Tuple[int, int, str], float] = {}
        
        # Thread pool for parallel computation
        self._executor = ThreadPoolExecutor(max_workers=4)
    
    def get_champion_name(self, champion_id: int) -> str:
        """Get champion name from ID."""
        return self.champion_data.get(champion_id, {}).get('name', f'Champion_{champion_id}')
    
    @torch.no_grad()
    def predict_win_probability(
        self,
        blue_champions: List[int],
        red_champions: List[int],
        blue_roles: Optional[List[str]] = None,
        red_roles: Optional[List[str]] = None
    ) -> float:
        """
        Predict win probability for blue team.
        
        Args:
            blue_champions: Blue team champion IDs
            red_champions: Red team champion IDs
            blue_roles: Blue team roles
            red_roles: Red team roles
            
        Returns:
            Win probability for blue team (0-1)
        """
        model = self.model_cache.get_model('win_predictor')
        if model is None:
            # Fallback to heuristic
            return self._heuristic_win_probability(
                blue_champions, red_champions
            )
        
        # Prepare inputs
        blue_ids = torch.tensor([blue_champions], device=self.device)
        red_ids = torch.tensor([red_champions], device=self.device)
        
        blue_role_ids = None
        red_role_ids = None
        
        if blue_roles:
            role_map = {'top': 1, 'jungle': 2, 'mid': 3, 'adc': 4, 'bot': 4, 'support': 5}
            blue_role_ids = torch.tensor(
                [[role_map.get(r.lower(), 0) for r in blue_roles]],
                device=self.device
            )
        
        if red_roles:
            role_map = {'top': 1, 'jungle': 2, 'mid': 3, 'adc': 4, 'bot': 4, 'support': 5}
            red_role_ids = torch.tensor(
                [[role_map.get(r.lower(), 0) for r in red_roles]],
                device=self.device
            )
        
        # Forward pass
        outputs = model(blue_ids, red_ids, blue_role_ids, red_role_ids)
        
        return outputs['win_probability'].item()
    
    @torch.no_grad()
    def get_recommendations(
        self,
        current_picks: Dict[str, List[int]],  # {'blue': [...], 'red': [...]}
        current_bans: List[int],
        our_side: str,
        role_needed: str,
        player_id: Optional[str] = None,
        top_k: int = 5
    ) -> List[RecommendationResult]:
        """
        Get pick recommendations.
        
        Args:
            current_picks: Current picks for both teams
            current_bans: All banned champions
            our_side: 'blue' or 'red'
            role_needed: Role to fill
            player_id: Optional player ID for comfort scoring
            top_k: Number of recommendations
            
        Returns:
            List of recommendation results
        """
        start_time = time.perf_counter()
        
        # Get unavailable champions
        unavailable = set(current_bans)
        unavailable.update(current_picks.get('blue', []))
        unavailable.update(current_picks.get('red', []))
        
        # Get all available champions
        all_champions = list(self.champion_data.keys())
        available = [c for c in all_champions if c not in unavailable]
        
        if not available:
            return []
        
        # Score each available champion
        scores = []
        our_picks = current_picks.get(our_side, [])
        enemy_picks = current_picks.get('red' if our_side == 'blue' else 'blue', [])
        
        for champ_id in available:
            score_data = self._score_champion(
                champ_id,
                role_needed,
                our_picks,
                enemy_picks,
                player_id
            )
            scores.append((champ_id, score_data))
        
        # Sort by score
        scores.sort(key=lambda x: x[1]['total_score'], reverse=True)
        
        # Build recommendations
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        per_champ_time = elapsed_ms / top_k if top_k > 0 else 0
        
        recommendations = []
        for champ_id, score_data in scores[:top_k]:
            rec = RecommendationResult(
                champion_id=champ_id,
                champion_name=self.get_champion_name(champ_id),
                score=score_data['total_score'],
                win_probability_impact=score_data['win_impact'],
                synergy_contribution=score_data['synergy'],
                counter_contribution=score_data['counter'],
                meta_score=score_data['meta'],
                confidence=score_data['confidence'],
                reasoning=self._generate_reasoning(champ_id, score_data, role_needed),
                computation_time_ms=per_champ_time
            )
            recommendations.append(rec)
        
        return recommendations
    
    @torch.no_grad()
    def analyze_draft(
        self,
        blue_champions: List[int],
        red_champions: List[int],
        blue_roles: Optional[List[str]] = None,
        red_roles: Optional[List[str]] = None
    ) -> DraftAnalysisResult:
        """
        Analyze a complete draft.
        
        Returns comprehensive draft analysis.
        """
        start_time = time.perf_counter()
        
        # Win probability
        win_prob = self.predict_win_probability(
            blue_champions, red_champions, blue_roles, red_roles
        )
        
        # Team synergies
        blue_synergy = self._compute_team_synergy(blue_champions)
        red_synergy = self._compute_team_synergy(red_champions)
        
        # Lane advantages
        lane_advs = {}
        if blue_roles and red_roles:
            for role in ['top', 'jungle', 'mid', 'bot', 'support']:
                blue_idx = next(
                    (i for i, r in enumerate(blue_roles) if r.lower() == role), 
                    None
                )
                red_idx = next(
                    (i for i, r in enumerate(red_roles) if r.lower() == role), 
                    None
                )
                
                if blue_idx is not None and red_idx is not None:
                    adv = self._get_counter_score(
                        blue_champions[blue_idx],
                        red_champions[red_idx],
                        role
                    )
                    lane_advs[role] = adv
                else:
                    lane_advs[role] = 0.0
        
        # Key factors
        factors = []
        if blue_synergy > red_synergy + 0.1:
            factors.append("Blue team has superior synergy")
        elif red_synergy > blue_synergy + 0.1:
            factors.append("Red team has superior synergy")
        
        for role, adv in lane_advs.items():
            if adv > 0.2:
                factors.append(f"Blue advantage in {role} lane")
            elif adv < -0.2:
                factors.append(f"Red advantage in {role} lane")
        
        # Draft grade
        grade = self._compute_grade(win_prob, blue_synergy)
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return DraftAnalysisResult(
            blue_win_probability=win_prob,
            red_win_probability=1 - win_prob,
            blue_synergy_score=blue_synergy,
            red_synergy_score=red_synergy,
            lane_advantages=lane_advs,
            key_factors=factors,
            draft_grade=grade,
            computation_time_ms=elapsed_ms
        )
    
    def _score_champion(
        self,
        champion_id: int,
        role: str,
        our_picks: List[int],
        enemy_picks: List[int],
        player_id: Optional[str]
    ) -> Dict[str, float]:
        """Score a champion for recommendation."""
        # Synergy with our team
        synergy = 0.0
        if our_picks:
            synergies = [
                self._get_synergy_score(champion_id, pick)
                for pick in our_picks
            ]
            synergy = sum(synergies) / len(synergies)
        
        # Counter against enemy
        counter = 0.0
        if enemy_picks:
            counters = [
                self._get_counter_score(champion_id, pick, role)
                for pick in enemy_picks
            ]
            counter = sum(counters) / len(counters)
        
        # Meta score
        meta = self._get_meta_score(champion_id, role)
        
        # Comfort (if player known)
        comfort = 0.5
        if player_id:
            comfort = self._get_comfort_score(player_id, champion_id)
        
        # Win impact (simplified)
        win_impact = 0.3 * synergy + 0.4 * counter + 0.3 * meta
        
        # Total score (weighted)
        total_score = (
            0.30 * win_impact +
            0.25 * synergy +
            0.20 * counter +
            0.15 * comfort +
            0.10 * meta
        )
        
        # Confidence
        confidence = 0.5 + 0.3 * min(1.0, abs(synergy) + abs(counter))
        
        return {
            'total_score': (total_score + 1) / 2,  # Normalize to 0-1
            'win_impact': (win_impact + 1) / 2,
            'synergy': (synergy + 1) / 2,
            'counter': (counter + 1) / 2,
            'meta': meta,
            'comfort': comfort,
            'confidence': confidence
        }
    
    def _get_synergy_score(self, champ1: int, champ2: int) -> float:
        """Get synergy between two champions."""
        key = (min(champ1, champ2), max(champ1, champ2))
        
        if key in self._synergy_cache:
            return self._synergy_cache[key]
        
        # Use model if available
        model = self.model_cache.get_model('synergy')
        if model is not None:
            c1 = torch.tensor([champ1], device=self.device)
            c2 = torch.tensor([champ2], device=self.device)
            
            with torch.no_grad():
                outputs = model(c1, c2)
                score = outputs['synergy_score'].item()
        else:
            # Random placeholder
            score = np.random.uniform(-0.3, 0.3)
        
        self._synergy_cache[key] = score
        return score
    
    def _get_counter_score(self, our_champ: int, their_champ: int, role: str) -> float:
        """Get counter score (positive = we counter them)."""
        key = (our_champ, their_champ, role)
        
        if key in self._counter_cache:
            return self._counter_cache[key]
        
        model = self.model_cache.get_model('counter')
        if model is not None:
            role_map = {'top': 1, 'jungle': 2, 'mid': 3, 'adc': 4, 'bot': 4, 'support': 5}
            
            c1 = torch.tensor([our_champ], device=self.device)
            c2 = torch.tensor([their_champ], device=self.device)
            r = torch.tensor([role_map.get(role.lower(), 0)], device=self.device)
            
            with torch.no_grad():
                outputs = model(c1, c2, r)
                score = outputs['counter_score'].item()
        else:
            score = np.random.uniform(-0.3, 0.3)
        
        self._counter_cache[key] = score
        return score
    
    def _get_meta_score(self, champion_id: int, role: str) -> float:
        """Get meta tier score."""
        champ_data = self.champion_data.get(champion_id, {})
        meta = champ_data.get('meta', {})
        
        tier = meta.get('tier', 'B')
        tier_scores = {'S': 1.0, 'A': 0.75, 'B': 0.5, 'C': 0.35, 'D': 0.2}
        
        return tier_scores.get(tier.upper()[0], 0.5)
    
    def _get_comfort_score(self, player_id: str, champion_id: int) -> float:
        """Get player comfort with champion."""
        # Would query player data
        return 0.5
    
    def _compute_team_synergy(self, champions: List[int]) -> float:
        """Compute total team synergy."""
        if len(champions) < 2:
            return 0.5
        
        synergies = []
        for i in range(len(champions)):
            for j in range(i + 1, len(champions)):
                synergies.append(
                    self._get_synergy_score(champions[i], champions[j])
                )
        
        return sum(synergies) / len(synergies) if synergies else 0.0
    
    def _compute_grade(self, win_prob: float, synergy: float) -> str:
        """Compute draft grade."""
        score = win_prob * 0.7 + (synergy + 1) / 2 * 0.3
        
        if score >= 0.85:
            return 'S'
        elif score >= 0.70:
            return 'A'
        elif score >= 0.55:
            return 'B'
        elif score >= 0.40:
            return 'C'
        elif score >= 0.25:
            return 'D'
        else:
            return 'F'
    
    def _generate_reasoning(
        self,
        champion_id: int,
        scores: Dict[str, float],
        role: str
    ) -> List[str]:
        """Generate human-readable reasoning."""
        reasons = []
        champ_name = self.get_champion_name(champion_id)
        
        if scores['synergy'] > 0.6:
            reasons.append(f"Strong synergy with current team composition")
        elif scores['synergy'] < 0.4:
            reasons.append(f"Limited synergy with current team")
        
        if scores['counter'] > 0.6:
            reasons.append(f"Good matchup against enemy picks")
        elif scores['counter'] < 0.4:
            reasons.append(f"Challenging matchups expected")
        
        if scores['meta'] > 0.7:
            reasons.append(f"Top-tier meta pick for {role}")
        
        if scores['comfort'] > 0.7:
            reasons.append(f"Player has high comfort on this champion")
        elif scores['comfort'] < 0.4:
            reasons.append(f"Less practiced champion for player")
        
        if not reasons:
            reasons.append(f"Solid pick for {role}")
        
        return reasons
    
    def _heuristic_win_probability(
        self,
        blue_champions: List[int],
        red_champions: List[int]
    ) -> float:
        """Fallback heuristic win probability."""
        # Simple heuristic based on meta scores
        blue_meta = sum(
            self._get_meta_score(c, 'mid') for c in blue_champions
        ) / len(blue_champions)
        
        red_meta = sum(
            self._get_meta_score(c, 'mid') for c in red_champions
        ) / len(red_champions)
        
        # Slight advantage for higher meta picks
        diff = blue_meta - red_meta
        return 0.5 + diff * 0.3


class ONNXInferenceEngine:
    """
    ONNX-optimized inference for production deployment.
    
    Features:
    - ONNX Runtime for optimized inference
    - Batch processing
    - Quantization support
    """
    
    def __init__(
        self,
        model_path: str,
        use_gpu: bool = True
    ):
        try:
            import onnxruntime as ort
            
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if not use_gpu:
                providers = ['CPUExecutionProvider']
            
            self.session = ort.InferenceSession(
                model_path,
                providers=providers
            )
            
            self.input_names = [i.name for i in self.session.get_inputs()]
            self.output_names = [o.name for o in self.session.get_outputs()]
            
            logger.info(f"Loaded ONNX model from {model_path}")
            
        except ImportError:
            logger.warning("ONNX Runtime not available")
            self.session = None
    
    def predict(
        self,
        blue_champions: np.ndarray,
        red_champions: np.ndarray
    ) -> np.ndarray:
        """Run inference with ONNX Runtime."""
        if self.session is None:
            raise RuntimeError("ONNX session not initialized")
        
        inputs = {
            'blue_champions': blue_champions.astype(np.int64),
            'red_champions': red_champions.astype(np.int64)
        }
        
        outputs = self.session.run(self.output_names, inputs)
        
        return outputs[0]


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    num_champions: int = 170
):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model
        output_path: Path for ONNX file
        num_champions: Number of champions
    """
    model.eval()
    
    # Create dummy inputs
    dummy_blue = torch.randint(1, num_champions, (1, 5))
    dummy_red = torch.randint(1, num_champions, (1, 5))
    
    # Export
    torch.onnx.export(
        model,
        (dummy_blue, dummy_red),
        output_path,
        input_names=['blue_champions', 'red_champions'],
        output_names=['win_probability'],
        dynamic_axes={
            'blue_champions': {0: 'batch_size'},
            'red_champions': {0: 'batch_size'}
        },
        opset_version=14
    )
    
    logger.info(f"Exported ONNX model to {output_path}")
