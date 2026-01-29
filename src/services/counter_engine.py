"""
Champion Counter Engine.

Computes and manages counter matchup data between champions.
Analyzes lane matchups with phase-specific advantages.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import structlog
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import (
    Champion,
    ChampionCounter,
    DraftPick,
    Game,
    PlayerPerformance,
)

logger = structlog.get_logger(__name__)


class GamePhase(Enum):
    """Game phase for matchup analysis."""
    EARLY = "early"    # 0-15 min
    MID = "mid"        # 15-25 min
    LATE = "late"      # 25+ min


class Role(Enum):
    """Player roles."""
    TOP = "top"
    JUNGLE = "jungle"
    MID = "mid"
    BOT = "bot"
    SUPPORT = "support"


@dataclass
class CounterResult:
    """Result of counter matchup computation."""
    champion_id: int
    champion_name: str
    counter_champion_id: int
    counter_champion_name: str
    role: str
    games_against: int
    wins_against: int
    win_rate: float
    counter_score: float
    early_advantage: float
    mid_advantage: float
    late_advantage: float
    confidence: float
    
    @property
    def is_counter(self) -> bool:
        """Check if this is a counter matchup (negative for champion)."""
        return self.counter_score < -0.1
    
    @property
    def is_favorable(self) -> bool:
        """Check if this is a favorable matchup."""
        return self.counter_score > 0.1
    
    @property
    def overall_advantage(self) -> float:
        """Weighted average of phase advantages."""
        return 0.3 * self.early_advantage + 0.4 * self.mid_advantage + 0.3 * self.late_advantage


class CounterEngine:
    """
    Engine for computing champion counter matchups.
    
    Analyzes lane matchups by:
    - Overall win rate in the matchup
    - Phase-specific performance (early/mid/late)
    - Lane statistics (gold diff, CS diff at key timings)
    """
    
    def __init__(self, min_games: int = 30):
        """
        Initialize counter engine.
        
        Args:
            min_games: Minimum games required for reliable counter data
        """
        self.min_games = min_games
    
    def compute_counter_score(
        self,
        wins_against: int,
        games_against: int,
        champion_avg_win_rate: float = 0.5
    ) -> tuple[float, float]:
        """
        Compute counter score for a matchup.
        
        Args:
            wins_against: Wins in this matchup
            games_against: Total games in this matchup
            champion_avg_win_rate: Champion's average win rate
            
        Returns:
            Tuple of (counter_score, confidence)
        """
        if games_against < self.min_games:
            return 0.0, 0.0
        
        win_rate = wins_against / games_against
        
        # Counter score: deviation from expected
        # Negative = countered, Positive = favorable
        counter_score = win_rate - champion_avg_win_rate
        
        # Normalize to -1 to 1 scale
        counter_score = max(-1.0, min(1.0, counter_score * 3))
        
        # Confidence based on sample size
        confidence = min(1.0, games_against / 100)
        
        return counter_score, confidence
    
    def compute_phase_advantage(
        self,
        champion_gold_at_15: float,
        opponent_gold_at_15: float,
        champion_gold_at_25: float,
        opponent_gold_at_25: float,
        champion_damage_share: float,
        win_rate: float
    ) -> tuple[float, float, float]:
        """
        Compute phase-specific advantages.
        
        Args:
            champion_gold_at_15: Champion's gold at 15 min
            opponent_gold_at_15: Opponent's gold at 15 min
            champion_gold_at_25: Champion's gold at 25 min
            opponent_gold_at_25: Opponent's gold at 25 min
            champion_damage_share: Champion's damage share
            win_rate: Overall win rate in matchup
            
        Returns:
            Tuple of (early_advantage, mid_advantage, late_advantage)
        """
        # Early advantage (based on 15 min gold diff)
        gold_diff_15 = champion_gold_at_15 - opponent_gold_at_15
        early_advantage = self._normalize_gold_advantage(gold_diff_15, 1500)
        
        # Mid advantage (based on 25 min gold diff)
        gold_diff_25 = champion_gold_at_25 - opponent_gold_at_25
        mid_raw = self._normalize_gold_advantage(gold_diff_25, 2500)
        
        # Adjust mid advantage based on damage share
        mid_advantage = mid_raw * 0.7 + (champion_damage_share - 0.2) * 0.3
        
        # Late advantage (inferred from win rate and damage share)
        # If champion wins more than expected in long games, they scale well
        late_advantage = (win_rate - 0.5) * 2 + (champion_damage_share - 0.2)
        
        # Clamp all values to -1 to 1
        early_advantage = max(-1.0, min(1.0, early_advantage))
        mid_advantage = max(-1.0, min(1.0, mid_advantage))
        late_advantage = max(-1.0, min(1.0, late_advantage))
        
        return early_advantage, mid_advantage, late_advantage
    
    def _normalize_gold_advantage(
        self,
        gold_diff: float,
        scale: float
    ) -> float:
        """Normalize gold difference to -1 to 1 scale."""
        return max(-1.0, min(1.0, gold_diff / scale))
    
    async def compute_all_counters(
        self,
        session: AsyncSession,
        patch_version: str,
        role: Optional[str] = None
    ) -> list[CounterResult]:
        """
        Compute counter matchups for all champion pairs.
        
        Args:
            session: Database session
            patch_version: Patch to filter data
            role: Optional role filter
            
        Returns:
            List of counter results
        """
        logger.info("Computing counters", patch_version=patch_version, role=role)
        
        # Get matchup data from games
        matchups = await self._get_matchup_data(session, patch_version, role)
        
        results = []
        for matchup_key, matchup_data in matchups.items():
            champ_id, counter_id, matchup_role = matchup_key
            
            counter_score, confidence = self.compute_counter_score(
                wins_against=matchup_data["wins"],
                games_against=matchup_data["games"],
                champion_avg_win_rate=matchup_data.get("avg_win_rate", 0.5)
            )
            
            # Phase advantages would require more detailed data
            early_adv = matchup_data.get("early_advantage", 0.0)
            mid_adv = matchup_data.get("mid_advantage", 0.0)
            late_adv = matchup_data.get("late_advantage", 0.0)
            
            if matchup_data["games"] < self.min_games:
                continue
            
            results.append(CounterResult(
                champion_id=champ_id,
                champion_name=matchup_data["champion_name"],
                counter_champion_id=counter_id,
                counter_champion_name=matchup_data["counter_name"],
                role=matchup_role,
                games_against=matchup_data["games"],
                wins_against=matchup_data["wins"],
                win_rate=matchup_data["wins"] / matchup_data["games"],
                counter_score=counter_score,
                early_advantage=early_adv,
                mid_advantage=mid_adv,
                late_advantage=late_adv,
                confidence=confidence
            ))
        
        logger.info("Computed counters", count=len(results))
        return results
    
    async def _get_matchup_data(
        self,
        session: AsyncSession,
        patch_version: str,
        role: Optional[str]
    ) -> dict:
        """Get matchup data from historical games."""
        # This would be a complex query joining picks from opposing teams
        # Simplified placeholder
        matchups: dict = {}
        return matchups
    
    async def save_counters(
        self,
        session: AsyncSession,
        results: list[CounterResult],
        patch_version: str
    ) -> int:
        """Save computed counters to database."""
        saved = 0
        
        for result in results:
            counter = ChampionCounter(
                champion_id=result.champion_id,
                counter_champion_id=result.counter_champion_id,
                role=result.role,
                games_against=result.games_against,
                wins_against=result.wins_against,
                win_rate_against=result.win_rate,
                counter_score=result.counter_score,
                early_advantage=result.early_advantage,
                mid_advantage=result.mid_advantage,
                late_advantage=result.late_advantage,
                patch_version=patch_version
            )
            session.add(counter)
            saved += 1
        
        await session.flush()
        logger.info("Saved counters", count=saved)
        return saved
    
    async def get_counters_for_champion(
        self,
        session: AsyncSession,
        champion_id: int,
        role: str,
        patch_version: Optional[str] = None,
        limit: int = 10
    ) -> list[ChampionCounter]:
        """
        Get best counters for a champion.
        
        Returns champions that counter the given champion (most negative counter_score).
        """
        query = (
            select(ChampionCounter)
            .where(
                ChampionCounter.champion_id == champion_id,
                ChampionCounter.role == role
            )
            .order_by(ChampionCounter.counter_score.asc())  # Most negative = best counter
            .limit(limit)
        )
        
        if patch_version:
            query = query.where(ChampionCounter.patch_version == patch_version)
        
        result = await session.execute(query)
        return list(result.scalars().all())
    
    async def get_favorable_matchups(
        self,
        session: AsyncSession,
        champion_id: int,
        role: str,
        patch_version: Optional[str] = None,
        limit: int = 10
    ) -> list[ChampionCounter]:
        """
        Get favorable matchups for a champion.
        
        Returns champions that the given champion counters (most positive counter_score).
        """
        query = (
            select(ChampionCounter)
            .where(
                ChampionCounter.counter_champion_id == champion_id,
                ChampionCounter.role == role
            )
            .order_by(ChampionCounter.counter_score.desc())  # Most positive = we counter them
            .limit(limit)
        )
        
        if patch_version:
            query = query.where(ChampionCounter.patch_version == patch_version)
        
        result = await session.execute(query)
        return list(result.scalars().all())
    
    def compute_matchup_advantage(
        self,
        our_champions: dict[str, int],  # role -> champion_id
        their_champions: dict[str, int],  # role -> champion_id
        counter_data: dict[tuple[int, int, str], float]  # (champ, counter, role) -> score
    ) -> dict[str, float]:
        """
        Compute lane matchup advantages for all roles.
        
        Args:
            our_champions: Our team's role -> champion mapping
            their_champions: Enemy team's role -> champion mapping
            counter_data: Counter scores lookup
            
        Returns:
            Dict mapping role to advantage score
        """
        advantages = {}
        
        for role in ["top", "jungle", "mid", "bot", "support"]:
            our_champ = our_champions.get(role)
            their_champ = their_champions.get(role)
            
            if our_champ and their_champ:
                # Look up our champion vs their champion
                key = (our_champ, their_champ, role)
                score = counter_data.get(key, 0.0)
                advantages[role] = score
            else:
                advantages[role] = 0.0
        
        return advantages
