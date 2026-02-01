"""
GRID Esports Data API Ingestion Service.

Provides async client for fetching esports data from GRID's GraphQL API.
Supports tournaments, series, games, teams, players, and draft data.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncGenerator, Optional

import httpx
import structlog

from config.settings import get_settings

logger = structlog.get_logger(__name__)


@dataclass
class GRIDTournament:
    """Tournament data from GRID."""
    id: str
    name: str
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None


@dataclass
class GRIDTeam:
    """Team data from GRID."""
    id: str
    name: str
    acronym: Optional[str] = None
    region: Optional[str] = None


@dataclass
class GRIDPlayer:
    """Player data from GRID."""
    id: str
    nickname: str
    team_id: Optional[str] = None
    role: Optional[str] = None


@dataclass
class GRIDDraftAction:
    """Single draft action (pick or ban)."""
    action_type: str  # 'pick' or 'ban'
    champion_id: str
    champion_name: str
    team_side: str  # 'blue' or 'red'
    sequence: int
    player_id: Optional[str] = None
    role: Optional[str] = None


@dataclass
class GRIDGame:
    """Game data including draft information."""
    id: str
    sequence_number: int
    winner_side: Optional[str] = None
    duration_seconds: Optional[int] = None
    picks: list[GRIDDraftAction] = field(default_factory=list)
    bans: list[GRIDDraftAction] = field(default_factory=list)


@dataclass
class GRIDSeries:
    """Series (match) data from GRID."""
    id: str
    tournament_id: str
    blue_team: GRIDTeam
    red_team: GRIDTeam
    winner_team_id: Optional[str] = None
    start_time: Optional[datetime] = None
    patch_version: Optional[str] = None
    games: list[GRIDGame] = field(default_factory=list)


class GRIDIngestionError(Exception):
    """Exception raised for GRID API errors."""
    pass


class GRIDIngestionService:
    """
    Async service for ingesting data from GRID Esports API.
    
    Uses GraphQL to fetch structured esports data including:
    - Tournaments and schedules
    - Teams and players
    - Series and games
    - Draft picks and bans
    - Player performance stats
    """
    
    # GraphQL Queries
    TOURNAMENTS_QUERY = """
    query GetTournaments($first: Int!, $after: String) {
        tournaments(
            first: $first
            after: $after
        ) {
            pageInfo {
                hasNextPage
                endCursor
            }
            edges {
                node {
                    id
                    name
                    startDate
                    endDate
                }
            }
        }
    }
    """
    
    SERIES_QUERY = """
    query GetSeries($tournamentId: ID!, $first: Int!, $after: String) {
        tournament(id: $tournamentId) {
            id
            name
            series(first: $first, after: $after) {
                pageInfo {
                    hasNextPage
                    endCursor
                }
                edges {
                    node {
                        id
                        startTimeScheduled
                        teams {
                            id
                            name
                            acronym
                        }
                    }
                }
            }
        }
    }
    """
    
    GAME_DRAFT_QUERY = """
    query GetGameDraft($seriesId: ID!) {
        series(id: $seriesId) {
            id
            games {
                id
                sequenceNumber
                finished
                clock {
                    currentSeconds
                }
                teams {
                    side
                    team {
                        id
                        name
                    }
                    won
                    players {
                        player {
                            id
                            nickname
                        }
                        character {
                            id
                            name
                        }
                        role
                    }
                    bans {
                        character {
                            id
                            name
                        }
                        sequence
                    }
                }
            }
        }
    }
    """
    
    PLAYER_STATS_QUERY = """
    query GetPlayerStats($gameId: ID!) {
        game(id: $gameId) {
            id
            teams {
                side
                players {
                    player {
                        id
                        nickname
                    }
                    character {
                        id
                        name
                    }
                    kills
                    deaths
                    assists
                    creepScore
                    goldEarned
                    damageDealtToChampions
                    visionScore
                }
            }
        }
    }
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        timeout: float = 30.0
    ):
        """
        Initialize GRID ingestion service.
        
        Args:
            api_key: GRID API key. Defaults to settings.
            api_url: GRID API URL. Defaults to settings.
            timeout: Request timeout in seconds.
        """
        settings = get_settings()
        self.api_key = api_key or settings.grid.api_key
        self.api_url = api_url or settings.grid.api_url
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
    
    async def __aenter__(self) -> "GRIDIngestionService":
        """Async context manager entry."""
        self._client = httpx.AsyncClient(
            headers={
                "x-api-key": self.api_key,
                "Content-Type": "application/json"
            },
            timeout=self.timeout
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    @property
    def client(self) -> httpx.AsyncClient:
        """Get HTTP client, raising if not initialized."""
        if self._client is None:
            raise RuntimeError(
                "GRIDIngestionService must be used as async context manager"
            )
        return self._client
    
    async def _execute_query(
        self,
        query: str,
        variables: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Execute GraphQL query against GRID API.
        
        Args:
            query: GraphQL query string
            variables: Query variables
            
        Returns:
            Response data
            
        Raises:
            GRIDIngestionError: If query fails
        """
        try:
            response = await self.client.post(
                self.api_url,
                json={"query": query, "variables": variables}
            )
            response.raise_for_status()
            
            result = response.json()
            
            if "errors" in result:
                error_messages = [e.get("message", str(e)) for e in result["errors"]]
                raise GRIDIngestionError(f"GraphQL errors: {error_messages}")
            
            return result.get("data", {})
            
        except httpx.HTTPStatusError as e:
            logger.error(
                "GRID API HTTP error",
                status_code=e.response.status_code,
                response_text=e.response.text
            )
            raise GRIDIngestionError(f"HTTP error: {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error("GRID API request error", error=str(e))
            raise GRIDIngestionError(f"Request error: {str(e)}")
    
    async def fetch_tournaments(
        self,
        game_title: str = "lol",
        limit: int = 50
    ) -> list[GRIDTournament]:
        """
        Fetch tournaments for a game title.
        
        Args:
            game_title: Game title ('lol', 'valorant', 'csgo', 'dota2')
            limit: Maximum tournaments to fetch
            
        Returns:
            List of tournament data
        """
        logger.info("Fetching tournaments", game_title=game_title, limit=limit)
        
        data = await self._execute_query(
            self.TOURNAMENTS_QUERY,
            {"first": limit, "after": None}
        )
        
        tournaments = []
        for edge in data.get("tournaments", {}).get("edges", []):
            node = edge["node"]
            tournaments.append(GRIDTournament(
                id=node["id"],
                name=node["name"],
                start_date=self._parse_datetime(node.get("startDate")),
                end_date=self._parse_datetime(node.get("endDate"))
            ))
        
        logger.info("Fetched tournaments", count=len(tournaments))
        return tournaments
    
    async def fetch_series_with_drafts(
        self,
        tournament_id: str,
        page_size: int = 20
    ) -> AsyncGenerator[GRIDSeries, None]:
        """
        Fetch series with draft data from a tournament.
        
        Uses pagination to stream results efficiently.
        
        Args:
            tournament_id: Tournament ID
            page_size: Number of series per page
            
        Yields:
            Series data with draft information
        """
        logger.info("Fetching series", tournament_id=tournament_id)
        
        after_cursor = None
        has_next = True
        
        while has_next:
            # Fetch page of series
            data = await self._execute_query(
                self.SERIES_QUERY,
                {
                    "tournamentId": tournament_id,
                    "first": page_size,
                    "after": after_cursor
                }
            )
            
            tournament_data = data.get("tournament", {})
            series_data = tournament_data.get("series", {})
            page_info = series_data.get("pageInfo", {})
            
            has_next = page_info.get("hasNextPage", False)
            after_cursor = page_info.get("endCursor")
            
            for edge in series_data.get("edges", []):
                node = edge["node"]
                
                # Fetch detailed draft data for each series
                series = await self._fetch_series_details(
                    node["id"],
                    tournament_id
                )
                if series:
                    yield series
    
    async def _fetch_series_details(
        self,
        series_id: str,
        tournament_id: str
    ) -> Optional[GRIDSeries]:
        """Fetch detailed series data including draft."""
        try:
            data = await self._execute_query(
                self.GAME_DRAFT_QUERY,
                {"seriesId": series_id}
            )
            
            series_data = data.get("series")
            if not series_data:
                return None
            
            games = []
            blue_team = None
            red_team = None
            winner_team_id = None
            
            for game_data in series_data.get("games", []):
                picks = []
                bans = []
                winner_side = None
                duration = None
                
                if game_data.get("clock"):
                    duration = game_data["clock"].get("currentSeconds")
                
                for team_data in game_data.get("teams", []):
                    side = team_data["side"].lower()
                    team_info = team_data["team"]
                    
                    # Extract team info
                    team = GRIDTeam(
                        id=team_info["id"],
                        name=team_info["name"]
                    )
                    
                    if side == "blue":
                        blue_team = team
                    else:
                        red_team = team
                    
                    if team_data.get("won"):
                        winner_side = side
                        winner_team_id = team.id
                    
                    # Extract picks
                    for i, player_data in enumerate(team_data.get("players", [])):
                        if player_data.get("character"):
                            picks.append(GRIDDraftAction(
                                action_type="pick",
                                champion_id=player_data["character"]["id"],
                                champion_name=player_data["character"]["name"],
                                team_side=side,
                                sequence=i + 1,
                                player_id=player_data["player"]["id"] if player_data.get("player") else None,
                                role=player_data.get("role")
                            ))
                    
                    # Extract bans
                    for ban_data in team_data.get("bans", []):
                        if ban_data.get("character"):
                            bans.append(GRIDDraftAction(
                                action_type="ban",
                                champion_id=ban_data["character"]["id"],
                                champion_name=ban_data["character"]["name"],
                                team_side=side,
                                sequence=ban_data.get("sequence", 0)
                            ))
                
                games.append(GRIDGame(
                    id=game_data["id"],
                    sequence_number=game_data.get("sequenceNumber", 1),
                    winner_side=winner_side,
                    duration_seconds=duration,
                    picks=picks,
                    bans=bans
                ))
            
            if not blue_team or not red_team:
                return None
            
            return GRIDSeries(
                id=series_id,
                tournament_id=tournament_id,
                blue_team=blue_team,
                red_team=red_team,
                winner_team_id=winner_team_id,
                games=games
            )
            
        except GRIDIngestionError as e:
            logger.warning("Failed to fetch series details", series_id=series_id, error=str(e))
            return None
    
    async def fetch_player_stats(
        self,
        game_id: str
    ) -> dict[str, dict[str, Any]]:
        """
        Fetch player performance stats for a game.
        
        Args:
            game_id: Game ID
            
        Returns:
            Dict mapping player ID to stats
        """
        data = await self._execute_query(
            self.PLAYER_STATS_QUERY,
            {"gameId": game_id}
        )
        
        stats = {}
        game_data = data.get("game", {})
        
        for team_data in game_data.get("teams", []):
            side = team_data["side"].lower()
            
            for player_data in team_data.get("players", []):
                player = player_data.get("player", {})
                player_id = player.get("id")
                
                if player_id:
                    stats[player_id] = {
                        "nickname": player.get("nickname"),
                        "team_side": side,
                        "champion_id": player_data.get("character", {}).get("id"),
                        "champion_name": player_data.get("character", {}).get("name"),
                        "kills": player_data.get("kills", 0),
                        "deaths": player_data.get("deaths", 0),
                        "assists": player_data.get("assists", 0),
                        "cs": player_data.get("creepScore", 0),
                        "gold": player_data.get("goldEarned", 0),
                        "damage_dealt": player_data.get("damageDealtToChampions", 0),
                        "vision_score": player_data.get("visionScore", 0)
                    }
        
        return stats
    
    async def test_connection(self) -> bool:
        """
        Test API connection and authentication.
        
        Returns:
            True if connection successful
        """
        try:
            # Simple query to test connection (introspection)
            query = """
            query {
                __schema {
                    types {
                        name
                    }
                }
            }
            """
            await self._execute_query(query, {})
            logger.info("GRID API connection successful")
            return True
        except GRIDIngestionError as e:
            logger.error("GRID API connection failed", error=str(e))
            return False
    
    @staticmethod
    def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
        """Parse ISO datetime string."""
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return None
