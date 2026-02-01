"""
Test script to verify real data recommendations
"""
import asyncio
import httpx
import json

async def main():
    print("Testing recommendations with REAL data...\n")
    
    async with httpx.AsyncClient(base_url="http://localhost:8000/api/v1") as client:
        # 1. Test Pick Recommendation (Blue Side, First Pick)
        print("1. Requesting Pick Recommendations (Blue Side, Top)...")
        # Let's say we picked nothing yet
        payload = {
            "draft_state": {
                "blue_picks": [],
                "red_picks": [],
                "blue_bans": [],
                "red_bans": [],
                "blue_roles": {},
                "red_roles": {},
                "patch_version": "26.02"
            },
            "our_side": "blue",
            "role_needed": "top"
        }
        
        response = await client.post("/draft/recommend/pick", json=payload)
        if response.status_code == 200:
            data = response.json()
            recs = data.get("recommendations", [])
            print(f"   Received {len(recs)} recommendations")
            for i, r in enumerate(recs[:3]):
                print(f"   {i+1}. {r['champion_name']} (Score: {r['score']})")
                print(f"      Reasoning: {r['reasoning']}")
        else:
            print(f"   Error: {response.status_code} - {response.text}")

        # 2. Test Pick Recommendation with Context (Synergy)
        print("\n2. Fetching Champions to test items...")
        champs_resp = await client.get("/meta/champions")
        
        if champs_resp.status_code != 200:
            print(f"   Error fetching champions: {champs_resp.status_code}")
            return
            
        champs_data = champs_resp.json()
        # champs_data is a list of dicts: [{"id": 1, "name": "Aatrox", ...}, ...]
        champs = {c['name']: c['id'] for c in champs_data}
        
        # Pick Lucian (if exists) and see recommendations
        lucian_id = champs.get("Lucian")
        
        if lucian_id:
            print(f"\n3. Testing Synergy for Lucian (ID: {lucian_id})...")
            # Clear previous state
            payload["draft_state"]["blue_picks"] = [{"champion_id": lucian_id, "role": "bot"}]
            payload["role_needed"] = "support"
            
            response = await client.post("/draft/recommend/pick", json=payload)
            if response.status_code == 200:
                data = response.json()
                recs = data.get("recommendations", [])
                for i, r in enumerate(recs[:3]):
                    print(f"   {i+1}. {r['champion_name']} (Score: {r['score']})")
                    print(f"      Reasoning: {r['reasoning']}")

if __name__ == "__main__":
    asyncio.run(main())
