"""
Database Models.
"""
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, Integer, Float, ForeignKey, DateTime, JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    """Base class for all models."""
    pass

class Champion(Base):
    """Champion static data."""
    __tablename__ = "champions"
    
    id: Mapped[int] = mapped_column(primary_key=True)
    riot_id: Mapped[str] = mapped_column(String, unique=True)
    name: Mapped[str] = mapped_column(String)
    title: Mapped[str] = mapped_column(String)
    tags: Mapped[List[str]] = mapped_column(JSON)
    difficulty: Mapped[int] = mapped_column(Integer)
    image_url: Mapped[Optional[str]] = mapped_column(String, nullable=True)

class Team(Base):
    """Esports Team."""
    __tablename__ = "teams"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    acronym: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    region: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    
    players: Mapped[List["Player"]] = relationship(back_populates="team")

class Player(Base):
    """Esports Player."""
    __tablename__ = "players"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    nickname: Mapped[str] = mapped_column(String)
    team_id: Mapped[Optional[str]] = mapped_column(ForeignKey("teams.id"), nullable=True)
    role: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    
    team: Mapped[Optional["Team"]] = relationship(back_populates="players")

class Match(Base):
    """Match Series."""
    __tablename__ = "matches"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    tournament_id: Mapped[str] = mapped_column(String)
    blue_team_id: Mapped[str] = mapped_column(ForeignKey("teams.id"))
    red_team_id: Mapped[str] = mapped_column(ForeignKey("teams.id"))
    winner_team_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    start_time: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    patch_version: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    
    games: Mapped[List["Game"]] = relationship(back_populates="match")

class Game(Base):
    """Single Game in a Series."""
    __tablename__ = "games"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id"))
    sequence_number: Mapped[int] = mapped_column(Integer)
    winner_side: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    duration_seconds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    
    match: Mapped["Match"] = relationship(back_populates="games")
    picks: Mapped[List["DraftPick"]] = relationship(back_populates="game")
    bans: Mapped[List["DraftBan"]] = relationship(back_populates="game")

class DraftPick(Base):
    """Draft Pick Action."""
    __tablename__ = "draft_picks"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(ForeignKey("games.id"))
    champion_id: Mapped[int] = mapped_column(Integer)
    champion_name: Mapped[str] = mapped_column(String)
    team_side: Mapped[str] = mapped_column(String)
    sequence: Mapped[int] = mapped_column(Integer)
    player_id: Mapped[Optional[str]] = mapped_column(ForeignKey("players.id"), nullable=True)
    role: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    
    game: Mapped["Game"] = relationship(back_populates="picks")

class DraftBan(Base):
    """Draft Ban Action."""
    __tablename__ = "draft_bans"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(ForeignKey("games.id"))
    champion_id: Mapped[int] = mapped_column(Integer)
    champion_name: Mapped[str] = mapped_column(String)
    team_side: Mapped[str] = mapped_column(String)
    sequence: Mapped[int] = mapped_column(Integer)
    
    game: Mapped["Game"] = relationship(back_populates="bans")

class PlayerPerformance(Base):
    """Player performance stats."""
    __tablename__ = "player_performances"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(ForeignKey("games.id"))
    player_id: Mapped[str] = mapped_column(ForeignKey("players.id"))
    champion_id: Mapped[int] = mapped_column(Integer)
    
    kills: Mapped[int] = mapped_column(Integer, default=0)
    deaths: Mapped[int] = mapped_column(Integer, default=0)
    assists: Mapped[int] = mapped_column(Integer, default=0)
    cs: Mapped[int] = mapped_column(Integer, default=0)
    gold: Mapped[int] = mapped_column(Integer, default=0)
    damage_dealt: Mapped[int] = mapped_column(Integer, default=0)
    vision_score: Mapped[int] = mapped_column(Integer, default=0)

class ChampionSynergy(Base):
    """Synergy stats between two champions."""
    __tablename__ = "champion_synergies"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    champion_1_id: Mapped[int] = mapped_column(Integer)
    champion_2_id: Mapped[int] = mapped_column(Integer)
    games_together: Mapped[int] = mapped_column(Integer, default=0)
    wins_together: Mapped[int] = mapped_column(Integer, default=0)
    win_rate: Mapped[float] = mapped_column(Float, default=0.0)
    synergy_score: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    patch_version: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class ChampionCounter(Base):
    """Counter stats matching actual database schema."""
    __tablename__ = "champion_counters"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    champion_id: Mapped[int] = mapped_column(Integer)
    counter_champion_id: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String)
    games_against: Mapped[int] = mapped_column(Integer, default=0)
    wins_against: Mapped[int] = mapped_column(Integer, default=0)
    win_rate_against: Mapped[float] = mapped_column(Float, default=0.0)
    counter_score: Mapped[float] = mapped_column(Float, default=0.0)
    early_advantage: Mapped[float] = mapped_column(Float, default=0.0)
    mid_advantage: Mapped[float] = mapped_column(Float, default=0.0)
    late_advantage: Mapped[float] = mapped_column(Float, default=0.0)
    patch_version: Mapped[str] = mapped_column(String)
    computed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class PlayerChampionPool(Base):
    """Player's champion pool stats."""
    __tablename__ = "player_champion_pools"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    player_id: Mapped[str] = mapped_column(ForeignKey("players.id"))
    champion_id: Mapped[int] = mapped_column(Integer)
    games_played: Mapped[int] = mapped_column(Integer, default=0)
    wins: Mapped[int] = mapped_column(Integer, default=0)
    kda: Mapped[float] = mapped_column(Float, default=0.0)
    last_played: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

class PatchMeta(Base):
    """Meta stats for a specific patch."""
    __tablename__ = "patch_meta"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    patch_version: Mapped[str] = mapped_column(String)
    champion_id: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String)
    pick_rate: Mapped[float] = mapped_column(Float)
    ban_rate: Mapped[float] = mapped_column(Float)
    win_rate: Mapped[float] = mapped_column(Float)
    tier: Mapped[str] = mapped_column(String)
