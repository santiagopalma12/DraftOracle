"""
Draft Optimizer Service.

Generates optimal pick and ban recommendations during draft.
Combines synergy analysis, counter matchups, and real pro match data.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import asyncio

import structlog
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import (
    Champion,
    ChampionSynergy,
    ChampionCounter,
    PlayerChampionPool,
    PatchMeta,
)
from src.services.synergy_engine import SynergyEngine
from src.services.counter_engine import CounterEngine

logger = structlog.get_logger(__name__)


class DraftSide(str, Enum):
    """Draft side."""
    BLUE = "blue"
    RED = "red"


class DraftPhase(str, Enum):
    """Current draft phase."""
    BAN_1 = "ban_1"      # First ban phase (3 bans each)
    PICK_1 = "pick_1"    # First pick phase
    BAN_2 = "ban_2"      # Second ban phase (2 bans each)
    PICK_2 = "pick_2"    # Second pick phase


@dataclass
class DraftState:
    """Current state of the draft."""
    blue_picks: list[int] = field(default_factory=list)
    red_picks: list[int] = field(default_factory=list)
    blue_bans: list[int] = field(default_factory=list)
    red_bans: list[int] = field(default_factory=list)
    blue_roles: dict[str, int] = field(default_factory=dict)
    red_roles: dict[str, int] = field(default_factory=dict)
    patch_version: str = ""
    blue_team_id: Optional[str] = None
    red_team_id: Optional[str] = None
    blue_player_ids: dict[str, str] = field(default_factory=dict)
    red_player_ids: dict[str, str] = field(default_factory=dict)
    
    @property
    def all_picked(self) -> set[int]:
        return set(self.blue_picks) | set(self.red_picks)
    
    @property
    def all_banned(self) -> set[int]:
        return set(self.blue_bans) | set(self.red_bans)
    
    @property
    def unavailable(self) -> set[int]:
        return self.all_picked | self.all_banned
    
    @property
    def current_phase(self) -> DraftPhase:
        total_bans = len(self.blue_bans) + len(self.red_bans)
        total_picks = len(self.blue_picks) + len(self.red_picks)
        
        if total_bans < 6:
            return DraftPhase.BAN_1
        elif total_picks < 6:
            return DraftPhase.PICK_1
        elif total_bans < 10:
            return DraftPhase.BAN_2
        else:
            return DraftPhase.PICK_2


@dataclass
class Recommendation:
    """Single draft recommendation with detailed reasoning."""
    champion_id: int
    champion_name: str
    score: float
    reasoning: list[str]
    win_probability_impact: float = 0.0
    synergy_score: float = 0.0
    counter_score: float = 0.0
    meta_score: float = 0.0
    comfort_score: float = 0.0
    confidence: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "champion_id": self.champion_id,
            "champion_name": self.champion_name,
            "score": round(self.score, 3),
            "reasoning": self.reasoning,
            "win_probability_impact": round(self.win_probability_impact, 3),
            "synergy_score": round(self.synergy_score, 3),
            "counter_score": round(self.counter_score, 3),
            "meta_score": round(self.meta_score, 3),
            "comfort_score": round(self.comfort_score, 3),
            "confidence": round(self.confidence, 3)
        }


@dataclass
class DetailedLaneMatchup:
    """Detailed technical analysis for a lane."""
    role: str
    blue_champion: Optional[str]
    red_champion: Optional[str]
    advantage: float
    phase_breakdown: dict[str, float]
    technical_description: list[str]

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "blue_champion": self.blue_champion,
            "red_champion": self.red_champion,
            "advantage": round(self.advantage, 3),
            "phase_breakdown": self.phase_breakdown,
            "technical_description": self.technical_description
        }


@dataclass
class DraftAnalysis:
    """Full draft analysis result."""
    blue_win_probability: float
    red_win_probability: float
    blue_synergy_score: float
    red_synergy_score: float
    lane_matchups: list[DetailedLaneMatchup]
    key_advantages: list[str]
    key_disadvantages: list[str]
    draft_grade: str


class DraftOptimizer:
    """
    Generates optimal draft recommendations using REAL pro match data.
    
    Uses actual synergy and counter statistics from imported GRID data.
    """
    
    WEIGHTS = {
        "win_impact": 0.30,
        "synergy": 0.25,
        "counter": 0.20,
        "comfort": 0.15,
        "meta": 0.10
    }
    
    def __init__(
        self,
        synergy_engine: Optional[SynergyEngine] = None,
        counter_engine: Optional[CounterEngine] = None
    ):
        self.synergy_engine = synergy_engine or SynergyEngine()
        self.counter_engine = counter_engine or CounterEngine()
    
    async def recommend_picks(
        self,
        session: AsyncSession,
        draft_state: DraftState,
        our_side: DraftSide,
        role_needed: str,
        player_id: Optional[str] = None,
        top_k: int = 5
    ) -> list[Recommendation]:
        """Recommend champion picks based on real pro match data."""
        logger.info(
            "Generating pick recommendations",
            side=our_side.value,
            role=role_needed
        )
        
        # Get available champions
        available = await self._get_available_champions(session, draft_state, role_needed)
        
        our_picks = draft_state.blue_picks if our_side == DraftSide.BLUE else draft_state.red_picks
        enemy_picks = draft_state.red_picks if our_side == DraftSide.BLUE else draft_state.blue_picks
        
        recommendations = []
        
        for champion in available:
            # Get REAL synergy data
            synergy, synergy_details = await self._compute_real_synergy(
                session, champion.id, our_picks
            )
            
            # Get REAL counter data
            counter, counter_details = await self._compute_real_counter(
                session, champion.id, enemy_picks
            )
            
            # Meta score from actual pick/win rate data
            meta = await self._get_champion_meta_score(session, champion.id)
            
            # Generate detailed reasoning
            reasoning = self._generate_detailed_pick_reasoning(
                champion.name,
                synergy, synergy_details,
                counter, counter_details,
                meta,
                role_needed,
                our_picks,
                enemy_picks
            )
            
            # Compute final score
            win_impact = 0.35 * synergy + 0.35 * counter + 0.30 * meta
            score = (
                self.WEIGHTS["win_impact"] * win_impact +
                self.WEIGHTS["synergy"] * synergy +
                self.WEIGHTS["counter"] * counter +
                self.WEIGHTS["meta"] * meta +
                self.WEIGHTS["comfort"] * 0.5
            )
            
            recommendations.append(Recommendation(
                champion_id=champion.id,
                champion_name=champion.name,
                score=score,
                reasoning=reasoning,
                win_probability_impact=win_impact,
                synergy_score=synergy,
                counter_score=counter,
                meta_score=meta,
                confidence=min(1.0, (synergy + counter + meta) / 1.5)
            ))
        
        recommendations.sort(key=lambda x: x.score, reverse=True)
        return recommendations[:top_k]
    
    async def recommend_bans(
        self,
        session: AsyncSession,
        draft_state: DraftState,
        our_side: DraftSide,
        opponent_team_id: Optional[str] = None,
        top_k: int = 5
    ) -> list[Recommendation]:
        """Recommend bans based on REAL pro match statistics."""
        logger.info("Generating ban recommendations", side=our_side.value)
        
        # Get champions with highest win rates as counters (most dangerous)
        dangerous = await self._get_most_dangerous_champions(session, draft_state)
        
        recommendations = []
        
        for champ_data in dangerous:
            champion = champ_data["champion"]
            threat_score = champ_data["threat_score"]
            stats = champ_data["stats"]
            
            reasoning = self._generate_detailed_ban_reasoning(
                champion.name,
                threat_score,
                stats
            )
            
            recommendations.append(Recommendation(
                champion_id=champion.id,
                champion_name=champion.name,
                score=threat_score,
                reasoning=reasoning,
                meta_score=stats.get("win_rate", 0.5),
                counter_score=stats.get("counter_power", 0),
                confidence=stats.get("confidence", 0.5)
            ))
        
        recommendations.sort(key=lambda x: x.score, reverse=True)
        return recommendations[:top_k]
    
    async def analyze_draft(
        self,
        session: AsyncSession,
        draft_state: DraftState
    ) -> DraftAnalysis:
        """Analyze draft with detailed technical breakdown."""
        # Compute team synergies from real data
        blue_synergy = await self._compute_team_synergy_real(session, draft_state.blue_picks)
        red_synergy = await self._compute_team_synergy_real(session, draft_state.red_picks)
        
        # Compute lane matchups with deep technical analysis
        lane_matchups = await self._compute_lane_matchups(
            session, draft_state.blue_roles, draft_state.red_roles
        )
        
        synergy_diff = blue_synergy - red_synergy
        matchup_sum = sum(lm.advantage for lm in lane_matchups)
        matchup_avg = matchup_sum / 5 if lane_matchups else 0
        
        blue_win_prob = 0.5 + 0.15 * synergy_diff + 0.10 * matchup_avg
        blue_win_prob = max(0.1, min(0.9, blue_win_prob))
        
        advantages = []
        disadvantages = []
        
        if blue_synergy > red_synergy + 0.1:
            advantages.append(f"Blue team has stronger synergy ({blue_synergy:.0%} vs {red_synergy:.0%})")
        elif red_synergy > blue_synergy + 0.1:
            disadvantages.append(f"Red team has stronger synergy ({red_synergy:.0%} vs {blue_synergy:.0%})")
        
        for matchup in lane_matchups:
            if matchup.advantage > 0.2:
                advantages.append(f"Blue has advantage in {matchup.role} ({matchup.advantage:+.0%})")
            elif matchup.advantage < -0.2:
                disadvantages.append(f"Red has advantage in {matchup.role} ({abs(matchup.advantage):.0%})")
        
        grade = self._compute_draft_grade(blue_win_prob, blue_synergy, matchup_avg)
        
        return DraftAnalysis(
            blue_win_probability=blue_win_prob,
            red_win_probability=1 - blue_win_prob,
            blue_synergy_score=blue_synergy,
            red_synergy_score=red_synergy,
            lane_matchups=lane_matchups,
            key_advantages=advantages,
            key_disadvantages=disadvantages,
            draft_grade=grade
        )
    
    # =========================================================================
    # NEW: Real Data Methods
    # =========================================================================
    
    async def _compute_real_synergy(
        self,
        session: AsyncSession,
        champion_id: int,
        team_picks: list[int]
    ) -> tuple[float, list[str]]:
        """Compute synergy using REAL pro match data."""
        if not team_picks:
            return 0.5, []
        
        total_synergy = 0.0
        details = []
        count = 0
        
        for pick_id in team_picks:
            c1, c2 = sorted([champion_id, pick_id])
            query = select(ChampionSynergy).where(
                ChampionSynergy.champion_1_id == c1,
                ChampionSynergy.champion_2_id == c2
            )
            result = await session.execute(query)
            synergy = result.scalar_one_or_none()
            
            if synergy:
                total_synergy += synergy.synergy_score
                count += 1
                # Get teammate name
                teammate_query = select(Champion.name).where(Champion.id == pick_id)
                teammate = (await session.execute(teammate_query)).scalar_one_or_none()
                if teammate:
                    win_rate_pct = synergy.win_rate * 100
                    if synergy.synergy_score > 0.3:
                        details.append(f"Strong synergy with {teammate} ({win_rate_pct:.0f}% WR together)")
                    elif synergy.synergy_score > 0.1:
                        details.append(f"Good synergy with {teammate} ({synergy.games_together} games)")
        
        if count == 0:
            return 0.5, ["No synergy data available"]
        
        normalized = (total_synergy / count + 1) / 2
        return max(0, min(1, normalized)), details
    
    async def _compute_real_counter(
        self,
        session: AsyncSession,
        champion_id: int,
        enemy_picks: list[int]
    ) -> tuple[float, list[str]]:
        """Compute counter performance using REAL pro match data."""
        if not enemy_picks:
            return 0.5, []
        
        total_advantage = 0.0
        details = []
        count = 0
        
        for enemy_id in enemy_picks:
            # Check how we perform against this enemy
            query = select(ChampionCounter).where(
                ChampionCounter.champion_id == champion_id,
                ChampionCounter.counter_champion_id == enemy_id
            )
            result = await session.execute(query)
            matchup = result.scalar_one_or_none()
            
            if matchup:
                total_advantage += matchup.counter_score
                count += 1
                # Get enemy name
                enemy_query = select(Champion.name).where(Champion.id == enemy_id)
                enemy_name = (await session.execute(enemy_query)).scalar_one_or_none()
                if enemy_name:
                    win_rate_pct = matchup.win_rate_against * 100
                    if matchup.counter_score > 0.2:
                        details.append(f"Counters {enemy_name} ({win_rate_pct:.0f}% WR)")
                    elif matchup.counter_score < -0.2:
                        details.append(f"Weak vs {enemy_name} ({win_rate_pct:.0f}% WR)")
        
        if count == 0:
            return 0.5, ["No matchup data for current draft"]
        
        normalized = (total_advantage / count + 1) / 2
        return max(0, min(1, normalized)), details
    
    async def _get_champion_meta_score(
        self,
        session: AsyncSession,
        champion_id: int
    ) -> float:
        """Get meta score based on pick/win rate from real data."""
        # Count total appearances and wins from synergy data
        query1 = select(
            func.sum(ChampionSynergy.wins_together),
            func.sum(ChampionSynergy.games_together)
        ).where(ChampionSynergy.champion_1_id == champion_id)
        
        query2 = select(
            func.sum(ChampionSynergy.wins_together),
            func.sum(ChampionSynergy.games_together)
        ).where(ChampionSynergy.champion_2_id == champion_id)
        
        result1 = await session.execute(query1)
        result2 = await session.execute(query2)
        
        row1 = result1.one()
        row2 = result2.one()
        
        total_wins = (row1[0] or 0) + (row2[0] or 0)
        total_games = (row1[1] or 0) + (row2[1] or 0)
        
        if total_games < 5:
            return 0.5
        
        win_rate = total_wins / total_games
        # Normalize: 50% WR = 0.5, 60% = 0.7, 40% = 0.3
        return max(0.2, min(0.9, win_rate + 0.2))
    
    async def _get_most_dangerous_champions(
        self,
        session: AsyncSession,
        draft_state: DraftState
    ) -> list[dict]:
        """Get most dangerous champions to ban based on real data."""
        # Get champions with highest counter power
        query = select(
            ChampionCounter.champion_id,
            func.avg(ChampionCounter.counter_score).label("avg_counter"),
            func.sum(ChampionCounter.games_against).label("total_games"),
            func.count().label("matchup_count")
        ).group_by(
            ChampionCounter.champion_id
        ).having(
            func.sum(ChampionCounter.games_against) >= 10
        ).order_by(
            desc("avg_counter")
        ).limit(30)
        
        result = await session.execute(query)
        rows = result.all()
        
        dangerous = []
        for row in rows:
            if row.champion_id in draft_state.unavailable:
                continue
                
            champ_query = select(Champion).where(Champion.id == row.champion_id)
            champ = (await session.execute(champ_query)).scalar_one_or_none()
            if not champ:
                continue
            
            # Calculate threat score
            avg_counter = row.avg_counter or 0
            confidence = min(1.0, row.total_games / 50)
            threat_score = (0.5 + avg_counter / 2) * (0.5 + 0.5 * confidence)
            
            dangerous.append({
                "champion": champ,
                "threat_score": threat_score,
                "stats": {
                    "win_rate": 0.5 + avg_counter / 2,
                    "counter_power": avg_counter,
                    "total_games": row.total_games,
                    "confidence": confidence
                }
            })
        
        return sorted(dangerous, key=lambda x: x["threat_score"], reverse=True)[:15]
    
    async def _compute_team_synergy_real(
        self,
        session: AsyncSession,
        team_picks: list[int]
    ) -> float:
        """Compute team synergy from real data."""
        if len(team_picks) < 2:
            return 0.5
        
        total = 0.0
        count = 0
        
        for i in range(len(team_picks)):
            for j in range(i + 1, len(team_picks)):
                c1, c2 = sorted([team_picks[i], team_picks[j]])
                query = select(ChampionSynergy).where(
                    ChampionSynergy.champion_1_id == c1,
                    ChampionSynergy.champion_2_id == c2
                )
                result = await session.execute(query)
                synergy = result.scalar_one_or_none()
                if synergy:
                    total += synergy.synergy_score
                    count += 1
        
        if count == 0:
            return 0.5
        
        avg = total / count
        return (avg + 1) / 2
    
    async def _compute_lane_matchups(
        self,
        session: AsyncSession,
        blue_roles: dict[str, int],
        red_roles: dict[str, int]
    ) -> list[DetailedLaneMatchup]:
        """Compute lane matchups with DEEP technical analysis using real data."""
        matchups = []
        
        for role in ["top", "jungle", "mid", "bot", "support"]:
            blue_champ_id = blue_roles.get(role)
            red_champ_id = red_roles.get(role)
            
            blue_name = None
            red_name = None
            
            if blue_champ_id:
                c_query = select(Champion.name).where(Champion.id == blue_champ_id)
                blue_name = (await session.execute(c_query)).scalar_one_or_none()
            
            if red_champ_id:
                c_query = select(Champion.name).where(Champion.id == red_champ_id)
                red_name = (await session.execute(c_query)).scalar_one_or_none()
            
            advantage = 0.0
            phase_breakdown = {
                "early": 0.0,
                "mid": 0.0,
                "late": 0.0
            }
            technical_desc = []
            
            if blue_champ_id and red_champ_id:
                # Check how blue performs vs red
                query = select(ChampionCounter).where(
                    ChampionCounter.champion_id == blue_champ_id,
                    ChampionCounter.counter_champion_id == red_champ_id
                )
                result = await session.execute(query)
                matchup = result.scalar_one_or_none()
                
                if matchup:
                    # Core advantage
                    advantage = matchup.counter_score
                    
                    # Phase breakdown (using real data from ingestion or defaults)
                    phase_breakdown = {
                        "early": matchup.early_advantage,
                        "mid": matchup.mid_advantage,
                        "late": matchup.late_advantage
                    }
                    
                    # Generate Technical Descriptions
                    
                    # 1. Overall Nature
                    win_rate = matchup.win_rate_against
                    if win_rate > 0.55:
                        technical_desc.append(f"Blue favored ({win_rate:.0%} WR)")
                    elif win_rate < 0.45:
                        technical_desc.append(f"Red favored ({1-win_rate:.0%} WR)")
                    else:
                        technical_desc.append("Skill Matchup")
                    
                    # 2. Phase Dynamics
                    if matchup.early_advantage > 0.15:
                        technical_desc.append("Early Game: Blue Lane Bully")
                    elif matchup.early_advantage < -0.15:
                        technical_desc.append("Early Game: Survive Lane")
                        
                    if matchup.late_advantage > 0.2:
                        technical_desc.append("Late Game: Hard Scaling Advantage (Blue)")
                    elif matchup.late_advantage < -0.2:
                        technical_desc.append("Late Game: Outscaled by Red")
                        
                    # 3. Specific Counter Type based on score
                    if advantage > 0.3:
                        technical_desc.append("HARD COUNTER")
                    elif advantage < -0.3:
                        technical_desc.append("HARD COUNTERED")
                else:
                    technical_desc.append("⚠️ Estimated (Global Stats)")
                    
                    # Fallback to general winrates
                    from src.db.models import PatchMeta
                    p_query = select(PatchMeta).where(
                        PatchMeta.champion_id.in_([blue_champ_id, red_champ_id]),
                        # Use loose patch matching or just most recent
                        PatchMeta.patch_version == self.patch_version
                    )
                    p_res = (await session.execute(p_query)).scalars().all()
                    
                    b_wr = 0.5
                    r_wr = 0.5
                    
                    for pm in p_res:
                        if pm.champion_id == blue_champ_id:
                            b_wr = pm.win_rate
                        elif pm.champion_id == red_champ_id:
                            r_wr = pm.win_rate
                            
                    # Calculate synthetic advantage from WR difference
                    # e.g., 52% vs 48% = 4% diff -> 0.2 advantage
                    wr_diff = b_wr - r_wr
                    advantage = wr_diff * 5.0 
                    
                    technical_desc.append(f"Win Rate: {b_wr:.1%} vs {r_wr:.1%}")
                    
                    if advantage > 0.1:
                        technical_desc.append("Blue Statistically Favored")
                    elif advantage < -0.1:
                        technical_desc.append("Red Statistically Favored")
                    else:
                        technical_desc.append("Even Statistical Matchup")
                        
                    # Estimate phases based on advantage direction
                    phase_breakdown = {
                        "early": advantage * 0.5,
                        "mid": advantage,
                        "late": advantage * 0.8
                    }
                    
            elif blue_champ_id:
                technical_desc.append("Waiting for opponent...")
            elif red_champ_id:
                technical_desc.append("Waiting for pick...")
            else:
                technical_desc.append("Open lane")
            
            matchups.append(DetailedLaneMatchup(
                role=role,
                blue_champion=blue_name,
                red_champion=red_name,
                advantage=advantage,
                phase_breakdown=phase_breakdown,
                technical_description=technical_desc
            ))
        
        return matchups
    
    # =========================================================================
    # Helper Methods  
    # =========================================================================
    
    async def _get_available_champions(
        self,
        session: AsyncSession,
        draft_state: DraftState,
        role: str
    ) -> list[Champion]:
        """Get available champions."""
        query = select(Champion).where(Champion.id.notin_(draft_state.unavailable))
        result = await session.execute(query)
        return list(result.scalars().all())
    
    def _generate_detailed_pick_reasoning(
        self,
        champion_name: str,
        synergy: float,
        synergy_details: list[str],
        counter: float,
        counter_details: list[str],
        meta: float,
        role: str,
        our_picks: list[int],
        enemy_picks: list[int]
    ) -> list[str]:
        """Generate detailed reasoning for pick recommendation."""
        reasons = []
        
        # Add synergy reasons
        if synergy > 0.65:
            reasons.append(f"🟢 Excellent team synergy ({synergy:.0%})")
        elif synergy > 0.55:
            reasons.append(f"🟡 Good team synergy ({synergy:.0%})")
        for detail in synergy_details[:2]:
            reasons.append(f"  • {detail}")
        
        # Add counter reasons
        if counter > 0.6:
            reasons.append(f"🟢 Strong into enemy comp ({counter:.0%})")
        elif counter < 0.4:
            reasons.append(f"🔴 Weak into enemy comp ({counter:.0%})")
        for detail in counter_details[:2]:
            reasons.append(f"  • {detail}")
        
        # Add meta reasons
        if meta > 0.7:
            reasons.append(f"🟢 Top tier meta pick")
        elif meta > 0.6:
            reasons.append(f"🟡 Solid meta choice")
        
        if not reasons:
            reasons.append(f"Viable option for {role}")
        
        return reasons
    
    def _generate_detailed_ban_reasoning(
        self,
        champion_name: str,
        threat_score: float,
        stats: dict
    ) -> list[str]:
        """Generate detailed reasoning for ban recommendation."""
        reasons = []
        
        win_rate = stats.get("win_rate", 0.5)
        counter_power = stats.get("counter_power", 0)
        total_games = stats.get("total_games", 0)
        
        if threat_score > 0.7:
            reasons.append(f"🔴 High threat priority ban")
        elif threat_score > 0.5:
            reasons.append(f"🟠 Moderate threat")
        
        if win_rate > 0.55:
            reasons.append(f"📊 High win rate: {win_rate:.0%}")
        
        if counter_power > 0.2:
            reasons.append(f"⚔️ Strong counter potential")
        
        if total_games > 50:
            reasons.append(f"📈 Proven in {total_games} pro games")
        
        if not reasons:
            reasons.append("Standard ban option")
        
        return reasons
    
    def _compute_draft_grade(
        self,
        win_prob: float,
        synergy: float,
        matchup_avg: float
    ) -> str:
        """Compute letter grade for draft."""
        score = win_prob * 0.5 + synergy * 0.25 + (matchup_avg + 1) / 2 * 0.25
        
        if score >= 0.85:
            return "S"
        elif score >= 0.7:
            return "A"
        elif score >= 0.55:
            return "B"
        elif score >= 0.4:
            return "C"
        elif score >= 0.25:
            return "D"
        else:
            return "F"
