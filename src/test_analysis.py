"""
sTest script to verify detailed technical draft analysis.
"""
import asyncio
import httpx
import json

async def main():
    print("Testing Detailed Matchup Analysis...\n")
    
    async with httpx.AsyncClient(base_url="http://localhost:8000/api/v1") as client:
        # 1. Get Champion IDs
        print("1. Fetching Champions...")
        champs_resp = await client.get("/meta/champions")
        if champs_resp.status_code != 200:
            print("Error fetching champions")
            return
            
        champs = {c['name']: c['id'] for c in champs_resp.json()}
        
        # Scenario: Bot Lane Matchup
        # Blue: Lucian (Bot), Maokai (Supp)
        # Red:  Caitlyn (Bot), Lux (Supp) (if exist)
        
        blue_bot = champs.get("Lucian")
        blue_supp = champs.get("Maokai")
        red_supp = champs.get("Lux") or champs.get("Karma")

        if not (blue_bot and blue_supp and red_supp):
             print("Could not find base champions.")
             return
             
        # Find a REAL counter for Lucian from our DB
        print(f"   Getting counters for Lucian (ID: {blue_bot})...")
        counters_resp = await client.get(f"/meta/champions/{blue_bot}/counters")
        if counters_resp.status_code == 200 and counters_resp.json():
            # Pick the champion Lucian has played against most
            counters = counters_resp.json()
            # Sort by games_against to ensure we have data
            counters.sort(key=lambda x: x['games_against'], reverse=True)
            
            if counters:
                red_bot_id = counters[0]['champion_id']
                red_bot_name = counters[0]['champion_name']
                print(f"   Found match history vs {red_bot_name} ({counters[0]['games_against']} games)")
            else:
                red_bot_id = champs.get("Varus") or 110 # Fallback
                print("   No counters found, using fallback Varus")
        else:
            red_bot_id = champs.get("Varus") or 110
            print("   Could not fetch counters, using fallback Varus")

        print(f"Matchup: Lucian vs {red_bot_id} (Red Bot)...")
        
        payload = {
            "blue_picks": [
                {"champion_id": blue_bot, "role": "bot"},
                {"champion_id": blue_supp, "role": "support"}
            ],
            "red_picks": [
                {"champion_id": red_bot_id, "role": "bot"},
                {"champion_id": red_supp, "role": "support"}
            ],
            "blue_bans": [],
            "red_bans": [],
            "blue_roles": {"bot": blue_bot, "support": blue_supp},
            "red_roles": {"bot": red_bot_id, "support": red_supp},
            "patch_version": "26.02"
        }
        
        print("\n2. Calling /draft/analyze...")
        response = await client.post("/draft/analyze", json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print(f"   Win Prob: Blue {data['blue_win_probability']:.1%} - Red {data['red_win_probability']:.1%}")
            
            print("\n   ⚔️ DETAILED LANE MATCHUPS:")
            for m in data['lane_matchups']:
                if m['blue_champion'] or m['red_champion']:
                    print(f"   [{m['role'].upper()}] {m['blue_champion']} vs {m['red_champion']}")
                    print(f"      Advantage: {m['advantage']:+.2f}")
                    print(f"      Phase Breakdown: {m['phase_breakdown']}")
                    print(f"      Technical Details: {m['technical_description']}")
                    print("-" * 40)
        else:
            print(f"   Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    asyncio.run(main())
