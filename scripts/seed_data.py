"""
Seed script to populate demo data for DraftOracle.
Run with: python -m scripts.seed_data
"""
import asyncio
import random
from datetime import datetime, timedelta

import asyncpg

DATABASE_URL = "postgresql://postgres:postgres@db:5432/draftoracle"

# Sample synergy pairs (champion_id pairs that work well together)
SYNERGY_PAIRS = [
    # Bot lane duos
    (51, 89),   # Caitlyn + Leona
    (51, 412),  # Caitlyn + Thresh
    (222, 267), # Jinx + Nami
    (145, 497), # Kai'Sa + Rakan
    (81, 117),  # Ezreal + Lulu
    (18, 40),   # Tristana + Janna
    (236, 412), # Lucian + Thresh
    (22, 99),   # Ashe + Lux
    
    # Jungle + Mid synergies
    (64, 7),    # Lee Sin + LeBlanc
    (107, 238), # Rengar + Zed
    (141, 134), # Kayn + Syndra
    (421, 61),  # Rek'Sai + Orianna
    (254, 103), # Vi + Ahri
    
    # Top + Jungle wombo combos
    (54, 32),   # Malphite + Amumu
    (57, 154),  # Maokai + Jarvan
    (516, 111), # Ornn + Nautilus
    (31, 113),  # Cho'Gath + Sejuani
    
    # Team fight comps
    (54, 61),   # Malphite + Orianna
    (57, 163),  # Maokai + Twitch
    (111, 86),  # Nautilus + Draven
]

# Counter matchups (champion_id that counters another)
COUNTER_MATCHUPS = [
    # Top lane
    {"champ": 266, "counter": 24, "role": "top"},   # Aatrox countered by Jax
    {"champ": 24, "counter": 58, "role": "top"},    # Jax countered by Renekton
    {"champ": 122, "counter": 114, "role": "top"},  # Darius countered by Fiora
    {"champ": 86, "counter": 8, "role": "top"},     # Garen countered by Vladimir
    {"champ": 39, "counter": 133, "role": "top"},   # Irelia countered by Quinn
    
    # Mid lane
    {"champ": 103, "counter": 238, "role": "mid"},  # Ahri countered by Zed
    {"champ": 238, "counter": 127, "role": "mid"},  # Zed countered by Lissandra
    {"champ": 134, "counter": 105, "role": "mid"},  # Syndra countered by Fizz
    {"champ": 61, "counter": 38, "role": "mid"},    # Orianna countered by Kassadin
    {"champ": 7, "counter": 8, "role": "mid"},      # LeBlanc countered by Vladimir
    
    # Jungle
    {"champ": 64, "counter": 28, "role": "jungle"}, # Lee Sin countered by Evelynn
    {"champ": 107, "counter": 421, "role": "jungle"}, # Rengar countered by Rek'Sai
    {"champ": 76, "counter": 203, "role": "jungle"}, # Nidalee countered by Kindred
    
    # Bot lane
    {"champ": 51, "counter": 119, "role": "bot"},   # Caitlyn countered by Draven
    {"champ": 222, "counter": 119, "role": "bot"},  # Jinx countered by Draven
    {"champ": 145, "counter": 22, "role": "bot"},   # Kai'Sa countered by Ashe
    
    # Support
    {"champ": 412, "counter": 432, "role": "support"}, # Thresh countered by Bard
    {"champ": 89, "counter": 25, "role": "support"},   # Leona countered by Morgana
    {"champ": 267, "counter": 111, "role": "support"}, # Nami countered by Nautilus
]


async def seed_data():
    print("Connecting to database...")
    conn = await asyncpg.connect(DATABASE_URL)
    
    # Get all champion IDs
    champions = await conn.fetch("SELECT id FROM champions")
    champion_ids = [c['id'] for c in champions]
    print(f"Found {len(champion_ids)} champions")
    
    if len(champion_ids) == 0:
        print("No champions in database! Cannot seed.")
        await conn.close()
        return
    
    # Seed Champion Synergies
    print("Seeding champion synergies...")
    synergy_count = 0
    
    for c1, c2 in SYNERGY_PAIRS:
        if c1 in champion_ids and c2 in champion_ids:
            # Ensure ordered pair
            if c1 > c2:
                c1, c2 = c2, c1
            
            # Check if exists
            exists = await conn.fetchval(
                "SELECT 1 FROM champion_synergies WHERE champion_1_id = $1 AND champion_2_id = $2",
                c1, c2
            )
            if not exists:
                games = random.randint(500, 5000)
                wins = int(games * random.uniform(0.52, 0.62))
                synergy_score = random.uniform(0.6, 0.95)
                
                await conn.execute("""
                    INSERT INTO champion_synergies 
                    (champion_1_id, champion_2_id, games_together, wins_together, win_rate, synergy_score, confidence, patch_version, computed_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                """, c1, c2, games, wins, wins/games, synergy_score, 0.8, "26.02", datetime.utcnow())
                synergy_count += 1
    
    # Also add random synergies between popular champs
    popular_champs = random.sample(champion_ids, min(30, len(champion_ids)))
    for _ in range(50):
        c1, c2 = random.sample(popular_champs, 2)
        if c1 > c2:
            c1, c2 = c2, c1
        
        exists = await conn.fetchval(
            "SELECT 1 FROM champion_synergies WHERE champion_1_id = $1 AND champion_2_id = $2",
            c1, c2
        )
        if not exists:
            games = random.randint(200, 2000)
            wins = int(games * random.uniform(0.48, 0.58))
            synergy_score = random.uniform(0.3, 0.7)
            
            await conn.execute("""
                INSERT INTO champion_synergies 
                (champion_1_id, champion_2_id, games_together, wins_together, win_rate, synergy_score, confidence, patch_version, computed_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """, c1, c2, games, wins, wins/games, synergy_score, 0.6, "26.02", datetime.utcnow())
            synergy_count += 1
    
    print(f"Added {synergy_count} synergy records")
    
    # Seed Champion Counters
    print("Seeding champion counters...")
    counter_count = 0
    
    for matchup in COUNTER_MATCHUPS:
        champ = matchup["champ"]
        counter = matchup["counter"]
        role = matchup["role"]
        
        if champ in champion_ids and counter in champion_ids:
            exists = await conn.fetchval(
                "SELECT 1 FROM champion_counters WHERE champion_id = $1 AND counter_champion_id = $2 AND role = $3",
                champ, counter, role
            )
            if not exists:
                games = random.randint(500, 3000)
                wins = int(games * random.uniform(0.35, 0.45))  # Counter wins = champ loses
                counter_score = random.uniform(-0.6, -0.2)  # Negative = countered
                
                await conn.execute("""
                    INSERT INTO champion_counters
                    (champion_id, counter_champion_id, role, games_against, wins_against, win_rate_against, 
                     counter_score, early_advantage, mid_advantage, late_advantage, patch_version, computed_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                """, champ, counter, role, games, wins, wins/games, 
                    counter_score, 
                    random.uniform(-0.3, -0.1),  # early
                    random.uniform(-0.4, -0.1),  # mid 
                    random.uniform(-0.3, 0.1),   # late
                    "26.02", datetime.utcnow())
                counter_count += 1
    
    # Add some random counter matchups
    for _ in range(100):
        champ = random.choice(champion_ids)
        counter = random.choice(champion_ids)
        if champ == counter:
            continue
        role = random.choice(["top", "jungle", "mid", "bot", "support"])
        
        exists = await conn.fetchval(
            "SELECT 1 FROM champion_counters WHERE champion_id = $1 AND counter_champion_id = $2 AND role = $3",
            champ, counter, role
        )
        if not exists:
            games = random.randint(100, 1000)
            is_counter = random.random() > 0.5
            if is_counter:
                wins = int(games * random.uniform(0.35, 0.48))
                counter_score = random.uniform(-0.5, -0.1)
            else:
                wins = int(games * random.uniform(0.52, 0.65))
                counter_score = random.uniform(0.1, 0.5)
            
            await conn.execute("""
                INSERT INTO champion_counters
                (champion_id, counter_champion_id, role, games_against, wins_against, win_rate_against,
                 counter_score, early_advantage, mid_advantage, late_advantage, patch_version, computed_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            """, champ, counter, role, games, wins, wins/games,
                counter_score,
                random.uniform(-0.3, 0.3),
                random.uniform(-0.3, 0.3),
                random.uniform(-0.3, 0.3),
                "26.02", datetime.utcnow())
            counter_count += 1
    
    print(f"Added {counter_count} counter records")
    
    # Seed Patch Meta
    print("Seeding patch meta...")
    meta_count = 0
    roles = ["top", "jungle", "mid", "bot", "support"]
    tiers = ["S", "A", "B", "C", "D"]
    
    for champ_id in champion_ids:
        role = random.choice(roles)
        pick_rate = random.uniform(0.01, 0.15)
        ban_rate = random.uniform(0.01, 0.30)
        win_rate = random.uniform(0.45, 0.55)
        tier = random.choice(tiers[:3]) if win_rate > 0.51 else random.choice(tiers[2:])
        
        await conn.execute("""
            INSERT INTO patch_meta (patch_version, champion_id, role, pick_rate, ban_rate, win_rate, tier)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
        """, "26.02", champ_id, role, pick_rate, ban_rate, win_rate, tier)
        meta_count += 1
    
    print(f"Added {meta_count} meta records")
    
    await conn.close()
    print("Done! Database seeded successfully.")


if __name__ == "__main__":
    asyncio.run(seed_data())
