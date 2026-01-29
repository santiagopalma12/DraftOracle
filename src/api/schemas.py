"""
Pydantic Schemas for Draft API.

Request and response models for the draft recommendation endpoints.
"""
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Side(str, Enum):
    """Draft side."""
    BLUE = "blue"
    RED = "red"


class Role(str, Enum):
    """Player role."""
    TOP = "top"
    JUNGLE = "jungle"
    MID = "mid"
    BOT = "bot"
    SUPPORT = "support"


# =============================================================================
# Request Models
# =============================================================================

class ChampionPick(BaseModel):
    """A single champion pick in the draft."""
    champion_id: int = Field(..., description="Champion database ID")
    role: Role = Field(..., description="Role for this pick")
    player_id: Optional[str] = Field(None, description="Player ID if known")


class DraftStateRequest(BaseModel):
    """Current state of the draft."""
    blue_picks: list[ChampionPick] = Field(
        default_factory=list,
        description="Blue team's picks"
    )
    red_picks: list[ChampionPick] = Field(
        default_factory=list,
        description="Red team's picks"
    )
    blue_bans: list[int] = Field(
        default_factory=list,
        description="Champion IDs banned by blue"
    )
    red_bans: list[int] = Field(
        default_factory=list,
        description="Champion IDs banned by red"
    )
    patch_version: str = Field(..., description="Current patch version")
    blue_team_id: Optional[str] = Field(None, description="Blue team ID")
    red_team_id: Optional[str] = Field(None, description="Red team ID")
    
    class Config:
        json_schema_extra = {
            "example": {
                "blue_picks": [
                    {"champion_id": 1, "role": "top"},
                    {"champion_id": 2, "role": "jungle"}
                ],
                "red_picks": [
                    {"champion_id": 3, "role": "mid"}
                ],
                "blue_bans": [10, 20, 30],
                "red_bans": [40, 50, 60],
                "patch_version": "26.02",
                "blue_team_id": "team_123",
                "red_team_id": "team_456"
            }
        }


class PickRecommendationRequest(BaseModel):
    """Request for pick recommendations."""
    draft_state: DraftStateRequest = Field(..., description="Current draft state")
    our_side: Side = Field(..., description="Our team's side")
    role_needed: Role = Field(..., description="Role to fill")
    player_id: Optional[str] = Field(None, description="Player ID for comfort scoring")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of recommendations")
    
    class Config:
        json_schema_extra = {
            "example": {
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [1, 2, 3],
                    "red_bans": [4, 5, 6],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "role_needed": "mid",
                "top_k": 5
            }
        }


class BanRecommendationRequest(BaseModel):
    """Request for ban recommendations."""
    draft_state: DraftStateRequest = Field(..., description="Current draft state")
    our_side: Side = Field(..., description="Our team's side")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of recommendations")
    
    class Config:
        json_schema_extra = {
            "example": {
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "top_k": 5
            }
        }


# =============================================================================
# Response Models
# =============================================================================

class RecommendationResponse(BaseModel):
    """Single recommendation response."""
    champion_id: int = Field(..., description="Champion ID")
    champion_name: str = Field(..., description="Champion name")
    score: float = Field(..., ge=0, le=1, description="Overall score (0-1)")
    reasoning: list[str] = Field(..., description="Explanation for recommendation")
    win_probability_impact: float = Field(
        ..., 
        description="Estimated impact on win probability"
    )
    synergy_score: float = Field(..., description="Synergy with team")
    counter_score: float = Field(..., description="Counter value against enemy")
    meta_score: float = Field(..., description="Meta tier score")
    comfort_score: float = Field(..., description="Player comfort score")
    confidence: float = Field(..., description="Confidence in recommendation")


class PickRecommendationResponse(BaseModel):
    """Response for pick recommendations."""
    recommendations: list[RecommendationResponse] = Field(
        ...,
        description="Ordered list of recommendations"
    )
    current_win_probability: float = Field(
        ...,
        description="Current estimated win probability"
    )
    computation_time_ms: float = Field(
        ...,
        description="Time to compute recommendations"
    )


class BanRecommendationResponse(BaseModel):
    """Response for ban recommendations."""
    recommendations: list[RecommendationResponse] = Field(
        ...,
        description="Ordered list of ban recommendations"
    )
    computation_time_ms: float = Field(
        ...,
        description="Time to compute recommendations"
    )


class LaneMatchup(BaseModel):
    """Lane matchup analysis."""
    role: Role
    blue_champion: Optional[str] = None
    red_champion: Optional[str] = None
    advantage: float = Field(..., description="Advantage for blue (-1 to 1)")
    phase_breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Advantage by game phase"
    )
    technical_description: list[str] = Field(
        default_factory=list,
        description="Detailed technical description of the matchup"
    )


class DraftAnalysisResponse(BaseModel):
    """Full draft analysis response."""
    blue_win_probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Blue team win probability"
    )
    red_win_probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Red team win probability"
    )
    blue_synergy_score: float = Field(..., description="Blue team synergy")
    red_synergy_score: float = Field(..., description="Red team synergy")
    lane_matchups: list[LaneMatchup] = Field(
        ...,
        description="Lane-by-lane matchup analysis"
    )
    key_advantages: list[str] = Field(..., description="Key advantages")
    key_disadvantages: list[str] = Field(..., description="Key disadvantages")
    draft_grade: str = Field(..., description="Overall draft grade (S-F)")


# =============================================================================
# Champion & Meta Schemas
# =============================================================================

class ChampionResponse(BaseModel):
    """Champion information."""
    id: int
    riot_id: str
    name: str
    title: str
    tags: list[str]
    difficulty: int
    image_url: Optional[str] = None


class MetaChampionResponse(BaseModel):
    """Champion meta information."""
    champion_id: int
    champion_name: str
    role: Role
    pick_rate: float
    ban_rate: float
    win_rate: float
    tier: str
    games_played: int


class MetaSnapshotResponse(BaseModel):
    """Current meta snapshot."""
    patch_version: str
    computed_at: datetime
    top_picks: list[MetaChampionResponse]
    top_bans: list[MetaChampionResponse]
    tier_list: dict[str, list[MetaChampionResponse]]


# =============================================================================
# Team & Player Schemas
# =============================================================================

class PlayerPoolResponse(BaseModel):
    """Player champion pool entry."""
    champion_id: int
    champion_name: str
    games_played: int
    win_rate: float
    comfort_score: float
    last_played_at: Optional[datetime] = None


class PlayerAnalysisResponse(BaseModel):
    """Player analysis."""
    player_id: str
    nickname: str
    role: Optional[str] = None
    champion_pool: list[PlayerPoolResponse]
    signature_champions: list[str]
    blindspot_roles: list[str]


class TeamAnalysisResponse(BaseModel):
    """Team analysis."""
    team_id: str
    name: str
    players: list[PlayerAnalysisResponse]
    preferred_compositions: list[str]
    common_bans_against: list[ChampionResponse]


# =============================================================================
# WebSocket Schemas
# =============================================================================

class WebSocketMessage(BaseModel):
    """Base WebSocket message."""
    type: str = Field(..., description="Message type")
    data: dict = Field(default_factory=dict, description="Message data")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DraftUpdateMessage(BaseModel):
    """Draft state update message."""
    type: str = "draft_update"
    action: str = Field(..., description="pick or ban")
    side: Side
    champion_id: int
    role: Optional[Role] = None
    sequence: int


class RecommendationUpdateMessage(BaseModel):
    """Recommendation update message."""
    type: str = "recommendations"
    recommendations: list[RecommendationResponse]
    current_win_probability: float
