"""
Draft API Routes.

REST endpoints for draft recommendations and analysis.
"""
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    PickRecommendationRequest,
    PickRecommendationResponse,
    BanRecommendationRequest,
    BanRecommendationResponse,
    DraftStateRequest,
    DraftAnalysisResponse,
    RecommendationResponse,
    LaneMatchup,
    Role,
)
from src.db.session import get_db_session
from src.services.draft_optimizer import (
    DraftOptimizer,
    DraftState,
    DraftSide,
)
from src.services.synergy_engine import SynergyEngine
from src.services.counter_engine import CounterEngine

router = APIRouter(prefix="/draft", tags=["draft"])


def get_draft_optimizer() -> DraftOptimizer:
    """Dependency to get draft optimizer instance."""
    synergy_engine = SynergyEngine()
    counter_engine = CounterEngine()
    return DraftOptimizer(synergy_engine, counter_engine)


def convert_to_draft_state(request: DraftStateRequest) -> DraftState:
    """Convert API request to internal DraftState."""
    return DraftState(
        blue_picks=[p.champion_id for p in request.blue_picks],
        red_picks=[p.champion_id for p in request.red_picks],
        blue_bans=request.blue_bans,
        red_bans=request.red_bans,
        blue_roles={p.role.value: p.champion_id for p in request.blue_picks},
        red_roles={p.role.value: p.champion_id for p in request.red_picks},
        patch_version=request.patch_version,
        blue_team_id=request.blue_team_id,
        red_team_id=request.red_team_id
    )


@router.post(
    "/recommend/pick",
    response_model=PickRecommendationResponse,
    summary="Get pick recommendations",
    description="Returns champion pick recommendations based on current draft state."
)
async def recommend_pick(
    request: PickRecommendationRequest,
    session: AsyncSession = Depends(get_db_session),
    optimizer: DraftOptimizer = Depends(get_draft_optimizer)
) -> PickRecommendationResponse:
    """
    Get champion pick recommendations.
    
    Analyzes the current draft state and recommends optimal picks
    considering synergy, counters, meta, and player comfort.
    """
    start_time = time.perf_counter()
    
    try:
        draft_state = convert_to_draft_state(request.draft_state)
        our_side = DraftSide(request.our_side.value)
        
        recommendations = await optimizer.recommend_picks(
            session=session,
            draft_state=draft_state,
            our_side=our_side,
            role_needed=request.role_needed.value,
            player_id=request.player_id,
            top_k=request.top_k
        )
        
        # Get current win probability
        analysis = await optimizer.analyze_draft(session, draft_state)
        current_win_prob = (
            analysis.blue_win_probability 
            if our_side == DraftSide.BLUE 
            else analysis.red_win_probability
        )
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return PickRecommendationResponse(
            recommendations=[
                RecommendationResponse(**r.to_dict()) 
                for r in recommendations
            ],
            current_win_probability=current_win_prob,
            computation_time_ms=round(elapsed_ms, 2)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/recommend/ban",
    response_model=BanRecommendationResponse,
    summary="Get ban recommendations",
    description="Returns champion ban recommendations based on meta and opponent."
)
async def recommend_ban(
    request: BanRecommendationRequest,
    session: AsyncSession = Depends(get_db_session),
    optimizer: DraftOptimizer = Depends(get_draft_optimizer)
) -> BanRecommendationResponse:
    """
    Get champion ban recommendations.
    
    Considers meta priority and opponent player pools for
    targeted bans.
    """
    start_time = time.perf_counter()
    
    try:
        draft_state = convert_to_draft_state(request.draft_state)
        our_side = DraftSide(request.our_side.value)
        
        # Determine opponent team ID
        opponent_team_id = (
            request.draft_state.red_team_id 
            if our_side == DraftSide.BLUE 
            else request.draft_state.blue_team_id
        )
        
        recommendations = await optimizer.recommend_bans(
            session=session,
            draft_state=draft_state,
            our_side=our_side,
            opponent_team_id=opponent_team_id,
            top_k=request.top_k
        )
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return BanRecommendationResponse(
            recommendations=[
                RecommendationResponse(**r.to_dict())
                for r in recommendations
            ],
            computation_time_ms=round(elapsed_ms, 2)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/analyze",
    response_model=DraftAnalysisResponse,
    summary="Analyze draft",
    description="Provides detailed analysis of a complete or partial draft."
)
async def analyze_draft(
    draft_state: DraftStateRequest,
    session: AsyncSession = Depends(get_db_session),
    optimizer: DraftOptimizer = Depends(get_draft_optimizer)
) -> DraftAnalysisResponse:
    """
    Analyze a draft composition.
    
    Returns win probability, synergy scores, lane matchups,
    and key insights about the draft.
    """
    try:
        internal_state = convert_to_draft_state(draft_state)
        analysis = await optimizer.analyze_draft(session, internal_state)
        
        # Convert lane matchups to response format
        lane_matchups = []
        for matchup in analysis.lane_matchups:
            lane_matchups.append(LaneMatchup(
                role=Role(matchup.role),
                blue_champion=matchup.blue_champion,
                red_champion=matchup.red_champion,
                advantage=matchup.advantage,
                phase_breakdown=matchup.phase_breakdown,
                technical_description=matchup.technical_description
            ))
        
        return DraftAnalysisResponse(
            blue_win_probability=analysis.blue_win_probability,
            red_win_probability=analysis.red_win_probability,
            blue_synergy_score=analysis.blue_synergy_score,
            red_synergy_score=analysis.red_synergy_score,
            lane_matchups=lane_matchups,
            key_advantages=analysis.key_advantages,
            key_disadvantages=analysis.key_disadvantages,
            draft_grade=analysis.draft_grade
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/health",
    summary="Health check",
    description="Check if the draft API is operational."
)
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "draft-api"}
