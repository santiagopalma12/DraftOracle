import requests
import json
import time

# API Configuration
BASE_URL = "http://localhost:8000/api/v1/draft"

# Common Data
DRAFT_STATE = {
    "blue_picks": [
        {"champion_id": 266, "role": "top"},   # Aatrox
        {"champion_id": 104, "role": "jungle"} # Graves
    ],
    "red_picks": [
        {"champion_id": 236, "role": "bot"}    # Lucian
    ],
    "blue_bans": [114], # Fiora
    "red_bans": [517],  # Sylas
    "patch_version": "14.1",
    "blue_team_id": "team_blue",
    "red_team_id": "team_red"
}

def print_separator(title):
    print(f"\n{'='*50}")
    print(f" 🧪 {title}")
    print(f"{'='*50}")

def test_pick_recommendation():
    print_separator("Testing Pick Recommendation")
    url = f"{BASE_URL}/recommend/pick"
    
    payload = {
        "draft_state": DRAFT_STATE,
        "our_side": "blue",
        "role_needed": "mid",
        "top_k": 3
    }
    
    print(f"🚀 POST {url}")
    try:
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Success!")
            print(f"Current Win Prob: {data['current_win_probability']:.2%}")
            print("\n📋 Recommendations (Mid Lane):")
            for rec in data.get("recommendations", []):
                print(f"  - {rec['champion_name']} (Score: {rec['score']:.2f})")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text}")
    except Exception as e:
        print(f"\n❌ Request failed: {e}")

def test_ban_recommendation():
    print_separator("Testing Ban Recommendation")
    url = f"{BASE_URL}/recommend/ban"
    
    payload = {
        "draft_state": DRAFT_STATE,
        "our_side": "blue",
        "top_k": 3
    }
    
    print(f"🚀 POST {url}")
    try:
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Success!")
            print("\n🚫 Recommended Bans:")
            for rec in data.get("recommendations", []):
                print(f"  - {rec['champion_name']} (Score: {rec['score']:.2f})")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text}")
    except Exception as e:
        print(f"\n❌ Request failed: {e}")

def test_draft_analysis():
    print_separator("Testing Draft Analysis")
    url = f"{BASE_URL}/analyze"
    
    # Note: /analyze endpoint expects DraftStateRequest directly as body
    payload = DRAFT_STATE
    
    print(f"🚀 POST {url}")
    try:
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            data = response.json()
            print("\n✅ Success!")
            print(f"Blue Win Prob: {data['blue_win_probability']:.2%}")
            print(f"Draft Grade: {data.get('draft_grade', 'N/A')}")
            
            print("\n⚔️ Lane Matchups:")
            for lane in data.get("lane_matchups", []):
                adv = lane['advantage']
                side = "Blue" if adv > 0 else "Red"
                print(f"  - {lane['role']}: {side} advantage ({abs(adv):.2f})")
        else:
            print(f"\n❌ Error {response.status_code}: {response.text}")
    except Exception as e:
        print(f"\n❌ Request failed: {e}")

def main():
    print("Starting API Tests...")
    print("Ensure Docker containers are running: 'docker-compose up'")
    
    test_pick_recommendation()
    test_ban_recommendation()
    test_draft_analysis()
    
    print("\n🏁 Use 'scripts/test_api_request.py' to run this again.")

if __name__ == "__main__":
    main()
