"""
Meta & Analytics API Routes.

Endpoints for meta snapshots, champion data, and analytics.
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    ChampionResponse,
    MetaChampionResponse,
    MetaSnapshotResponse,
    Role,
)
from src.db.session import get_db_session
from src.db.models import Champion, PatchMeta

router = APIRouter(prefix="/meta", tags=["meta"])


@router.get(
    "/current",
    response_model=MetaSnapshotResponse,
    summary="Get current meta",
    description="Returns the current meta snapshot with tier lists."
)
async def get_current_meta(
    patch_version: Optional[str] = Query(None, description="Patch version, defaults to latest"),
    session: AsyncSession = Depends(get_db_session)
) -> MetaSnapshotResponse:
    """
    Get current meta snapshot.
    
    Returns top picks, top bans, and tier list for the current patch.
    """
    # Get latest patch if not specified
    if not patch_version:
        result = await session.execute(
            select(PatchMeta.patch_version)
            .order_by(PatchMeta.computed_at.desc())
            .limit(1)
        )
        row = result.first()
        if not row:
            raise HTTPException(status_code=404, detail="No meta data found")
        patch_version = row[0]
    
    # Get meta data for patch
    result = await session.execute(
        select(PatchMeta, Champion)
        .join(Champion, PatchMeta.champion_id == Champion.id)
        .where(PatchMeta.patch_version == patch_version)
        .order_by(PatchMeta.pick_rate.desc())
    )
    
    rows = result.all()
    
    if not rows:
        raise HTTPException(status_code=404, detail=f"No meta data for patch {patch_version}")
    
    # Organize by tier
    tier_list: dict[str, list[MetaChampionResponse]] = {
        "S": [], "A": [], "B": [], "C": [], "D": []
    }
    
    all_meta = []
    for meta, champ in rows:
        meta_response = MetaChampionResponse(
            champion_id=champ.id,
            champion_name=champ.name,
            role=Role(meta.role) if meta.role in [r.value for r in Role] else Role.MID,
            pick_rate=meta.pick_rate,
            ban_rate=meta.ban_rate,
            win_rate=meta.win_rate,
            tier=meta.tier,
            games_played=meta.games_played
        )
        all_meta.append(meta_response)
        
        if meta.tier in tier_list:
            tier_list[meta.tier].append(meta_response)
    
    # Top picks and bans
    top_picks = sorted(all_meta, key=lambda x: x.pick_rate, reverse=True)[:10]
    top_bans = sorted(all_meta, key=lambda x: x.ban_rate, reverse=True)[:10]
    
    return MetaSnapshotResponse(
        patch_version=patch_version,
        computed_at=rows[0][0].computed_at if rows else None,
        top_picks=top_picks,
        top_bans=top_bans,
        tier_list=tier_list
    )


@router.get(
    "/champions",
    response_model=list[ChampionResponse],
    summary="Get all champions",
    description="Returns all champions with their metadata."
)
async def get_champions(
    session: AsyncSession = Depends(get_db_session)
) -> list[ChampionResponse]:
    """Get all champions."""
    result = await session.execute(select(Champion))
    champions = result.scalars().all()
    
    return [
        ChampionResponse(
            id=c.id,
            riot_id=c.riot_id,
            name=c.name,
            title=c.title or "",
            tags=c.tags or [],
            difficulty=c.difficulty,
            image_url=c.image_url
        )
        for c in champions
    ]


@router.get(
    "/champions/{champion_id}",
    response_model=ChampionResponse,
    summary="Get champion by ID",
    description="Returns champion details by database ID."
)
async def get_champion(
    champion_id: int,
    session: AsyncSession = Depends(get_db_session)
) -> ChampionResponse:
    """Get champion by ID."""
    result = await session.execute(
        select(Champion).where(Champion.id == champion_id)
    )
    champion = result.scalar_one_or_none()
    
    if not champion:
        raise HTTPException(status_code=404, detail="Champion not found")
    
    return ChampionResponse(
        id=champion.id,
        riot_id=champion.riot_id,
        name=champion.name,
        title=champion.title or "",
        tags=champion.tags or [],
        difficulty=champion.difficulty,
        image_url=champion.image_url
    )


@router.get(
    "/champions/{champion_id}/synergies",
    summary="Get champion synergies",
    description="Returns champions that synergize well with the given champion."
)
async def get_champion_synergies(
    champion_id: int,
    patch_version: Optional[str] = None,
    limit: int = Query(default=10, ge=1, le=50),
    session: AsyncSession = Depends(get_db_session)
):
    """Get best synergies for a champion."""
    from src.db.models import ChampionSynergy
    
    query = (
        select(ChampionSynergy, Champion)
        .join(
            Champion,
            (ChampionSynergy.champion_2_id == Champion.id) |
            (ChampionSynergy.champion_1_id == Champion.id)
        )
        .where(
            (ChampionSynergy.champion_1_id == champion_id) |
            (ChampionSynergy.champion_2_id == champion_id)
        )
        .where(Champion.id != champion_id)
        .order_by(ChampionSynergy.synergy_score.desc())
        .limit(limit)
    )
    
    if patch_version:
        query = query.where(ChampionSynergy.patch_version == patch_version)
    
    result = await session.execute(query)
    rows = result.all()
    
    synergies = []
    for synergy, champ in rows:
        synergies.append({
            "champion_id": champ.id,
            "champion_name": champ.name,
            "synergy_score": synergy.synergy_score,
            "win_rate": synergy.win_rate,
            "games_together": synergy.games_together,
            "confidence": synergy.confidence
        })
    
    return synergies


@router.get(
    "/champions/{champion_id}/counters",
    summary="Get champion counters",
    description="Returns champions that counter the given champion."
)
async def get_champion_counters(
    champion_id: int,
    role: Optional[Role] = None,
    patch_version: Optional[str] = None,
    limit: int = Query(default=10, ge=1, le=50),
    session: AsyncSession = Depends(get_db_session)
):
    """Get counters for a champion."""
    from src.db.models import ChampionCounter
    
    query = (
        select(ChampionCounter, Champion)
        .join(Champion, ChampionCounter.counter_champion_id == Champion.id)
        .where(ChampionCounter.champion_id == champion_id)
        .order_by(ChampionCounter.counter_score.asc())
        .limit(limit)
    )
    
    if role:
        query = query.where(ChampionCounter.role == role.value)
    
    if patch_version:
        query = query.where(ChampionCounter.patch_version == patch_version)
    
    result = await session.execute(query)
    rows = result.all()
    
    counters = []
    for counter, champ in rows:
        counters.append({
            "champion_id": champ.id,
            "champion_name": champ.name,
            "role": counter.role,
            "counter_score": counter.counter_score,
            "win_rate": counter.win_rate_against,
            "games_against": counter.games_against,
            "early_advantage": counter.early_advantage,
            "mid_advantage": counter.mid_advantage,
            "late_advantage": counter.late_advantage
        })
    
    return counters
