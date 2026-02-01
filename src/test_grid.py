"""
Extract real draft data from GRID seriesState files
"""
import asyncio
import sys
sys.path.insert(0, '/app')

import httpx
from config.settings import get_settings
import json


async def main():
    settings = get_settings()
    api_key = settings.grid_api_key
    
    print("Extracting real draft data from GRID...\n")
    
    async with httpx.AsyncClient(
        headers={"x-api-key": api_key},
        timeout=60.0
    ) as client:
        
        # Get a series with file available
        series_id = "2825123"  # Vivo Keyd Stars vs FlyQuest
        
        print(f"1. Downloading end-state for series {series_id}...")
        response = await client.get(
            f"https://api.grid.gg/file-download/end-state/grid/series/{series_id}"
        )
        
        if response.status_code != 200:
            print(f"Error: {response.status_code} - {response.text[:200]}")
            return
            
        data = response.json()
        state = data.get("seriesState", {})
        
        # Explore structure
        print("\nTop-level keys in seriesState:")
        for key in state.keys():
            val = state[key]
            if isinstance(val, list):
                print(f"  - {key}: list of {len(val)} items")
            elif isinstance(val, dict):
                print(f"  - {key}: dict with keys {list(val.keys())[:5]}")
            else:
                print(f"  - {key}: {type(val).__name__} = {str(val)[:50]}")
        
        # Look at games
        if "games" in state:
            games = state["games"]
            print(f"\n2. Found {len(games)} games")
            
            for i, game in enumerate(games[:2]):  # First 2 games
                print(f"\n--- Game {i+1} ---")
                print(f"Game keys: {list(game.keys())}")
                
                if "teams" in game:
                    for team in game["teams"]:
                        team_name = team.get("name", "?")
                        side = team.get("side", "?")
                        won = team.get("won", False)
                        print(f"\n  Team: {team_name} ({side}) - Won: {won}")
                        
                        # Bans
                        if "bans" in team:
                            bans = team["bans"]
                            ban_names = [b.get("character", {}).get("name", "?") for b in bans]
                            print(f"    Bans: {ban_names}")
                        
                        # Players/Picks
                        if "players" in team:
                            print("    Picks:")
                            for player in team["players"]:
                                champ = player.get("character", {}).get("name", "?")
                                role = player.get("role", "?")
                                print(f"      - {role}: {champ}")


if __name__ == "__main__":
    asyncio.run(main())
