"""
Synergy Engine.

Calculates synergy scores between champions based on historical match data.
"""
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_

from src.db.models import ChampionSynergy

class SynergyEngine:
    """
    Engine for calculating champion synergies.
    
    Uses pairwise win rates and Wilson confidence intervals to determine
    how well champions work together.
    """
    
    async def get_synergy(
        self,
        session: AsyncSession,
        champion_id_1: int,
        champion_id_2: int,
        patch_version: Optional[str] = None
    ) -> Optional[ChampionSynergy]:
        """
        Get synergy data between two champions.
        
        Args:
            session: Database session
            champion_id_1: First champion ID
            champion_id_2: Second champion ID
            patch_version: Optional patch version to filter
            
        Returns:
            ChampionSynergy object or None
        """
        # Ensure consistent ordering for lookup
        c1, c2 = sorted([champion_id_1, champion_id_2])
        
        query = select(ChampionSynergy).where(
            and_(
                ChampionSynergy.champion_1_id == c1,
                ChampionSynergy.champion_2_id == c2
            )
        )
        result = await session.execute(query)
        return result.scalar_one_or_none()

    def compute_team_synergy(
        self,
        synergy_matrix: dict[tuple[int, int], float],
        team_picks: list[int]
    ) -> float:
        """
        Compute total team synergy score from pairwise matrix.
        
        Args:
            synergy_matrix: Dictionary mapping (c1, c2) -> score
            team_picks: List of champion IDs
            
        Returns:
            Normalized synergy score (0-1)
        """
        if not synergy_matrix:
            return 0.5
            
        total = sum(synergy_matrix.values())
        count = len(synergy_matrix)
        
        if count == 0:
            return 0.5
            
        # Normalize assuming input scores are -1 to 1
        avg = total / count
        return (avg + 1) / 2
    
    async def get_team_synergy(
        self,
        session: AsyncSession,
        champion_ids: list[int]
    ) -> float:
        """
        Calculate total synergy score for a team composition.
        
        Args:
            session: Database session
            champion_ids: List of champion IDs in team
            
        Returns:
            Normalized team synergy score (0 to 1)
        """
        if len(champion_ids) < 2:
            return 0.5
            
        total_synergy = 0.0
        pairs_count = 0
        
        # Calculate pairwise synergy for all combinations
        for i in range(len(champion_ids)):
            for j in range(i + 1, len(champion_ids)):
                synergy = await self.get_synergy(
                    session,
                    champion_ids[i],
                    champion_ids[j]
                )
                if synergy:
                    total_synergy += synergy.synergy_score
                    pairs_count += 1
        
        if pairs_count == 0:
            return 0.5
            
        # Normalize to 0-1 range (assuming synergy is -1 to 1)
        # Average synergy will be between -1 and 1
        avg_synergy = total_synergy / pairs_count
        
        # Shift to 0-1
        normalized = (avg_synergy + 1) / 2
        return max(0.0, min(1.0, normalized))
