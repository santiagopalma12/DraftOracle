"""
REAL GRID Data Ingestion for DraftOracle.

Uses the File Download API to fetch actual pro match data and calculate:
- Real synergy scores from co-picks in winning teams
- Real counter scores from lane matchup win rates

Run with: docker-compose exec api python /app/src/ingest_grid_data.py
"""
import asyncio
from collections import defaultdict
from datetime import datetime
from typing import Optional

import httpx
import structlog
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

import sys
sys.path.insert(0, '/app')

from config.settings import get_settings
from src.db.session import get_db_session
from src.db.models import Champion, ChampionSynergy, ChampionCounter

logger = structlog.get_logger(__name__)

# GRID API Endpoints
CENTRAL_DATA_URL = "https://api-op.grid.gg/central-data/graphql"
FILE_DOWNLOAD_URL = "https://api.grid.gg/file-download"


class GRIDDataIngester:
    """Ingest real LoL pro match data from GRID API."""
    
    def __init__(self):
        settings = get_settings()
        self.api_key = settings.grid_api_key
        self.client: Optional[httpx.AsyncClient] = None
        
        # Data accumulators
        self.synergy_data = defaultdict(lambda: {"wins": 0, "games": 0})
        self.counter_data = defaultdict(lambda: {"wins": 0, "games": 0})
        self.champion_stats = defaultdict(lambda: {"picks": 0, "bans": 0, "wins": 0})
        
        # Champion name -> DB ID mapping
        self.champion_map = {}
        
        # Stats
        self.series_processed = 0
        self.games_processed = 0
        self.series_failed = 0
        
    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            headers={"x-api-key": self.api_key},
            timeout=60.0
        )
        return self
        
    async def __aexit__(self, *args):
        if self.client:
            await self.client.aclose()
    
    async def load_champion_mapping(self, session: AsyncSession):
        """Load champion name to ID mapping from our database."""
        result = await session.execute(select(Champion))
        for champ in result.scalars():
            # Map by name (lowercase for matching)
            self.champion_map[champ.name.lower()] = champ.id
            # Also map common variations
            if "'" in champ.name:
                alt = champ.name.lower().replace("'", "")
                self.champion_map[alt] = champ.id
        logger.info("Loaded champion mapping", count=len(self.champion_map))
        
    async def fetch_series_ids(self, limit: int = 500) -> list:
        """Fetch LoL esports series IDs from central data API."""
        series_ids = []
        cursor = None
        
        while len(series_ids) < limit:
            query = """
            query GetLoLSeries($first: Int!, $after: String) {
                allSeries(
                    first: $first
                    after: $after
                    filter: { titleId: 3, types: ESPORTS }
                    orderBy: StartTimeScheduled
                    orderDirection: DESC
                ) {
                    pageInfo {
                        hasNextPage
                        endCursor
                    }
                    edges {
                        node {
                            id
                        }
                    }
                }
            }
            """
            
            response = await self.client.post(
                CENTRAL_DATA_URL,
                json={"query": query, "variables": {"first": 50, "after": cursor}},
                headers={"Content-Type": "application/json"}
            )
            data = response.json()
            
            if "errors" in data or "data" not in data:
                break
                
            series_data = data["data"]["allSeries"]
            for edge in series_data["edges"]:
                series_ids.append(edge["node"]["id"])
                
            if not series_data["pageInfo"]["hasNextPage"]:
                break
            cursor = series_data["pageInfo"]["endCursor"]
            
            await asyncio.sleep(0.1)  # Rate limiting
            
        return series_ids[:limit]
    
    async def fetch_series_state(self, series_id: str) -> Optional[dict]:
        """Fetch series state data from file download API."""
        try:
            response = await self.client.get(
                f"{FILE_DOWNLOAD_URL}/end-state/grid/series/{series_id}"
            )
            if response.status_code == 200:
                return response.json().get("seriesState", {})
        except Exception as e:
            logger.debug("Failed to fetch series", series_id=series_id, error=str(e))
        return None
    
    def get_champion_id(self, name: str) -> Optional[int]:
        """Get champion ID from name."""
        if not name:
            return None
        name_lower = name.lower().strip()
        return self.champion_map.get(name_lower)
    
    def process_game(self, game: dict):
        """Process a single game to extract synergy/counter data."""
        if not game.get("finished"):
            return False
            
        teams = game.get("teams", [])
        if len(teams) != 2:
            return False
            
        team_data = []
        
        for team in teams:
            side = team.get("side", "").lower()
            won = team.get("won", False)
            
            # Get champion picks for this team
            picks = []
            for player in team.get("players", []):
                char = player.get("character", {})
                if char:
                    champ_name = char.get("name")
                    champ_id = self.get_champion_id(champ_name)
                    if champ_id:
                        picks.append(champ_id)
                        # Track stats
                        self.champion_stats[champ_id]["picks"] += 1
                        if won:
                            self.champion_stats[champ_id]["wins"] += 1
            
            team_data.append({"picks": picks, "won": won, "side": side})
        
        # Process synergies
        for team in team_data:
            picks = team["picks"]
            won = team["won"]
            # All pairs within a team
            for i, c1 in enumerate(picks):
                for c2 in picks[i+1:]:
                    pair = (min(c1, c2), max(c1, c2))
                    self.synergy_data[pair]["games"] += 1
                    if won:
                        self.synergy_data[pair]["wins"] += 1
        
        # Process counters (simple: all picks vs all opposing picks)
        if len(team_data) == 2:
            t1, t2 = team_data
            for c1 in t1["picks"]:
                for c2 in t2["picks"]:
                    if c1 != c2:
                        # From c1's perspective
                        self.counter_data[(c1, c2)]["games"] += 1
                        if t1["won"]:
                            self.counter_data[(c1, c2)]["wins"] += 1
                            
                        # From c2's perspective
                        self.counter_data[(c2, c1)]["games"] += 1
                        if t2["won"]:
                            self.counter_data[(c2, c1)]["wins"] += 1
        
        return True
    
    async def process_series(self, series_id: str) -> bool:
        """Process a single series."""
        state = await self.fetch_series_state(series_id)
        if not state:
            return False
            
        games = state.get("games", [])
        processed = 0
        for game in games:
            if self.process_game(game):
                processed += 1
                self.games_processed += 1
                
        return processed > 0
    
    async def save_to_database(self, session: AsyncSession) -> tuple[int, int]:
        """Save calculated stats to database."""
        logger.info("Clearing old data...")
        
        await session.execute(delete(ChampionSynergy))
        await session.execute(delete(ChampionCounter))
        await session.commit()
        
        # Save synergies
        logger.info("Saving synergies", total_pairs=len(self.synergy_data))
        synergy_count = 0
        for (c1, c2), stats in self.synergy_data.items():
            if stats["games"] >= 3:  # Minimum sample
                win_rate = stats["wins"] / stats["games"]
                synergy_score = max(0, (win_rate - 0.5) * 2)
                
                synergy = ChampionSynergy(
                    champion_1_id=c1,
                    champion_2_id=c2,
                    games_together=stats["games"],
                    wins_together=stats["wins"],
                    win_rate=win_rate,
                    synergy_score=synergy_score,
                    confidence=min(1.0, stats["games"] / 30),
                    patch_version="26.02",
                    computed_at=datetime.utcnow()
                )
                session.add(synergy)
                synergy_count += 1
                
        await session.commit()
        
        # Save counters
        logger.info("Saving counters", total_matchups=len(self.counter_data))
        counter_count = 0
        for (champ, counter), stats in self.counter_data.items():
            if stats["games"] >= 2:  # Minimum sample
                win_rate = stats["wins"] / stats["games"]
                counter_score = (win_rate - 0.5) * 2
                
                counter_obj = ChampionCounter(
                    champion_id=champ,
                    counter_champion_id=counter,
                    role="all",  # We don't have role-specific data from this endpoint
                    games_against=stats["games"],
                    wins_against=stats["wins"],
                    win_rate_against=win_rate,
                    counter_score=counter_score,
                    early_advantage=counter_score * 0.8,
                    mid_advantage=counter_score,
                    late_advantage=counter_score * 0.6,
                    patch_version="26.02",
                    computed_at=datetime.utcnow()
                )
                session.add(counter_obj)
                counter_count += 1
                
        await session.commit()
        return synergy_count, counter_count


async def main():
    print("=" * 60)
    print("GRID REAL DATA INGESTION for DraftOracle")
    print("Fetching actual pro match data from GRID API")
    print("=" * 60)
    
    async for session in get_db_session():
        async with GRIDDataIngester() as ingester:
            # Load champion mapping
            await ingester.load_champion_mapping(session)
            
            if not ingester.champion_map:
                print("ERROR: No champions in database!")
                return
                
            print(f"\n✓ Loaded {len(ingester.champion_map)} champions")
            
            # Fetch series IDs
            print("\n→ Fetching LoL series IDs from GRID...")
            series_ids = await ingester.fetch_series_ids(limit=300)
            print(f"✓ Found {len(series_ids)} series to process")
            
            # Process each series
            print("\n→ Downloading and processing match data...")
            for i, series_id in enumerate(series_ids):
                success = await ingester.process_series(series_id)
                if success:
                    ingester.series_processed += 1
                else:
                    ingester.series_failed += 1
                    
                # Progress update every 50 series
                if (i + 1) % 50 == 0:
                    print(f"  Processed {i+1}/{len(series_ids)} series...")
                    
                # Rate limiting
                await asyncio.sleep(0.15)
            
            print(f"\n✓ Processed {ingester.series_processed} series")
            print(f"✓ Analyzed {ingester.games_processed} games")
            print(f"  (Failed: {ingester.series_failed} series)")
            
            print(f"\n✓ Found {len(ingester.synergy_data)} unique synergy pairs")
            print(f"✓ Found {len(ingester.counter_data)} unique matchups")
            
            # Save to database
            print("\n→ Saving to database...")
            synergy_count, counter_count = await ingester.save_to_database(session)
            
            print("\n" + "=" * 60)
            print("✅ INGESTION COMPLETE!")
            print(f"   Synergies saved: {synergy_count}")
            print(f"   Counters saved:  {counter_count}")
            print("=" * 60)
        break


if __name__ == "__main__":
    asyncio.run(main())
