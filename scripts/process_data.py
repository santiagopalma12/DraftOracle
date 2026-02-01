"""
Data Processing Script.

Prepares raw match data for ML training.

Usage:
    python -m scripts.process_data --input data/raw --output data/processed
"""
import argparse
import json
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_matches(
    input_path: Path,
    output_path: Path,
    min_games: int = 30
) -> int:
    """Process match data for win prediction training."""
    matches = []
    
    # Load raw matches
    for file in input_path.glob('*.json'):
        with open(file) as f:
            data = json.load(f)
            if isinstance(data, list):
                matches.extend(data)
            else:
                matches.append(data)
    
    logger.info(f"Loaded {len(matches)} raw matches")
    
    # Process into training format
    processed = []
    
    for match in matches:
        try:
            # Extract teams
            blue = match.get('blue_team', match.get('teams', {}).get('blue', {}))
            red = match.get('red_team', match.get('teams', {}).get('red', {}))
            
            # Get picks
            blue_picks = []
            red_picks = []
            blue_roles = []
            red_roles = []
            
            for pick in blue.get('picks', []):
                if isinstance(pick, dict):
                    blue_picks.append(pick.get('champion_id', pick.get('champion', 0)))
                    blue_roles.append(pick.get('role', 'unknown'))
                else:
                    blue_picks.append(pick)
                    blue_roles.append('unknown')
            
            for pick in red.get('picks', []):
                if isinstance(pick, dict):
                    red_picks.append(pick.get('champion_id', pick.get('champion', 0)))
                    red_roles.append(pick.get('role', 'unknown'))
                else:
                    red_picks.append(pick)
                    red_roles.append('unknown')
            
            # Skip incomplete drafts
            if len(blue_picks) < 5 or len(red_picks) < 5:
                continue
            
            # Determine winner
            winner = match.get('winner', match.get('winning_team', ''))
            if winner not in ['blue', 'red']:
                if match.get('blue_win') or match.get('blue_team_win'):
                    winner = 'blue'
                elif match.get('red_win') or match.get('red_team_win'):
                    winner = 'red'
                else:
                    continue
            
            processed.append({
                'blue_picks': blue_picks[:5],
                'red_picks': red_picks[:5],
                'blue_roles': blue_roles[:5],
                'red_roles': red_roles[:5],
                'winner': winner,
                'patch': match.get('patch', match.get('patch_version', '')),
                'match_id': match.get('id', match.get('match_id', ''))
            })
            
        except Exception as e:
            logger.warning(f"Error processing match: {e}")
            continue
    
    logger.info(f"Processed {len(processed)} valid matches")
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        for match in processed:
            f.write(json.dumps(match) + '\n')
    
    return len(processed)


def compute_synergies(
    input_path: Path,
    output_path: Path,
    min_games: int = 30
) -> int:
    """Compute synergy pairs from match data."""
    # Track pair statistics
    pair_stats = defaultdict(lambda: {'wins': 0, 'games': 0})
    champ_stats = defaultdict(lambda: {'wins': 0, 'games': 0})
    
    # Load matches
    with open(input_path) as f:
        for line in f:
            if not line.strip():
                continue
            
            match = json.loads(line)
            
            for side in ['blue', 'red']:
                picks = match.get(f'{side}_picks', [])
                won = match['winner'] == side
                
                # Track individual champion stats
                for champ in picks:
                    champ_stats[champ]['games'] += 1
                    if won:
                        champ_stats[champ]['wins'] += 1
                
                # Track pair stats
                for i in range(len(picks)):
                    for j in range(i + 1, len(picks)):
                        pair = tuple(sorted([picks[i], picks[j]]))
                        pair_stats[pair]['games'] += 1
                        if won:
                            pair_stats[pair]['wins'] += 1
    
    logger.info(f"Tracked {len(pair_stats)} unique pairs")
    
    # Compute synergy scores
    synergies = []
    
    for (c1, c2), stats in pair_stats.items():
        if stats['games'] < min_games:
            continue
        
        # Win rate together
        actual_wr = stats['wins'] / stats['games']
        
        # Expected win rate (average of individual)
        c1_wr = champ_stats[c1]['wins'] / max(champ_stats[c1]['games'], 1)
        c2_wr = champ_stats[c2]['wins'] / max(champ_stats[c2]['games'], 1)
        expected_wr = (c1_wr + c2_wr) / 2
        
        # Synergy delta
        synergy_delta = actual_wr - expected_wr
        
        # Normalize to [-1, 1]
        synergy_score = max(-1, min(1, synergy_delta * 5))
        
        synergies.append({
            'champ_1': c1,
            'champ_2': c2,
            'games': stats['games'],
            'wins': stats['wins'],
            'win_rate': actual_wr,
            'expected_win_rate': expected_wr,
            'synergy_delta': synergy_delta,
            'synergy_score': synergy_score
        })
    
    # Sort by absolute synergy
    synergies.sort(key=lambda x: abs(x['synergy_score']), reverse=True)
    
    logger.info(f"Computed {len(synergies)} synergy pairs (min {min_games} games)")
    
    # Save
    with open(output_path, 'w') as f:
        for syn in synergies:
            f.write(json.dumps(syn) + '\n')
    
    return len(synergies)


def compute_counters(
    input_path: Path,
    output_path: Path,
    min_games: int = 20
) -> int:
    """Compute counter matchups from match data."""
    # Track matchup statistics by role
    matchup_stats = defaultdict(lambda: {'wins': 0, 'games': 0})
    
    # Load matches
    with open(input_path) as f:
        for line in f:
            if not line.strip():
                continue
            
            match = json.loads(line)
            
            blue_picks = match.get('blue_picks', [])
            red_picks = match.get('red_picks', [])
            blue_roles = match.get('blue_roles', [])
            red_roles = match.get('red_roles', [])
            
            # Match by role
            role_map = {'top': 0, 'jungle': 1, 'mid': 2, 'adc': 3, 'bot': 3, 'support': 4}
            
            blue_by_role = {}
            red_by_role = {}
            
            for i, (champ, role) in enumerate(zip(blue_picks, blue_roles)):
                r = role.lower() if isinstance(role, str) else 'unknown'
                if r in role_map:
                    blue_by_role[role_map[r]] = champ
            
            for i, (champ, role) in enumerate(zip(red_picks, red_roles)):
                r = role.lower() if isinstance(role, str) else 'unknown'
                if r in role_map:
                    red_by_role[role_map[r]] = champ
            
            # Record matchups
            for role_idx in range(5):
                if role_idx in blue_by_role and role_idx in red_by_role:
                    blue_champ = blue_by_role[role_idx]
                    red_champ = red_by_role[role_idx]
                    
                    blue_key = (blue_champ, red_champ, role_idx)
                    red_key = (red_champ, blue_champ, role_idx)
                    
                    matchup_stats[blue_key]['games'] += 1
                    matchup_stats[red_key]['games'] += 1
                    
                    if match['winner'] == 'blue':
                        matchup_stats[blue_key]['wins'] += 1
                    else:
                        matchup_stats[red_key]['wins'] += 1
    
    logger.info(f"Tracked {len(matchup_stats)} matchups")
    
    # Compute counter scores
    role_names = ['top', 'jungle', 'mid', 'adc', 'support']
    counters = []
    
    for (champ, counter, role_idx), stats in matchup_stats.items():
        if stats['games'] < min_games:
            continue
        
        win_rate = stats['wins'] / stats['games']
        counter_score = (win_rate - 0.5) * 2  # Normalize to [-1, 1]
        
        counters.append({
            'champion_id': champ,
            'counter_id': counter,
            'role': role_names[role_idx],
            'games': stats['games'],
            'wins': stats['wins'],
            'win_rate': win_rate,
            'counter_score': counter_score
        })
    
    # Sort by counter strength
    counters.sort(key=lambda x: abs(x['counter_score']), reverse=True)
    
    logger.info(f"Computed {len(counters)} counter matchups (min {min_games} games)")
    
    # Save
    with open(output_path, 'w') as f:
        for c in counters:
            f.write(json.dumps(c) + '\n')
    
    return len(counters)


def split_data(
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
):
    """Split data into train/val/test."""
    random.seed(seed)
    
    samples = []
    with open(input_path) as f:
        samples = f.readlines()
    
    random.shuffle(samples)
    
    n = len(samples)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    splits = {
        'train': samples[:train_end],
        'val': samples[train_end:val_end],
        'test': samples[val_end:]
    }
    
    base_name = input_path.stem
    
    for split_name, split_data in splits.items():
        output_path = output_dir / f'{base_name}_{split_name}.jsonl'
        with open(output_path, 'w') as f:
            f.writelines(split_data)
        logger.info(f"Saved {len(split_data)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Process data for ML training')
    
    parser.add_argument('--input', '-i', type=str, required=True, help='Input path')
    parser.add_argument('--output', '-o', type=str, required=True, help='Output path')
    parser.add_argument('--task', '-t', type=str, default='matches',
                       choices=['matches', 'synergy', 'counter', 'split'],
                       help='Processing task')
    parser.add_argument('--min-games', type=int, default=30, help='Minimum games')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if args.task == 'matches':
        count = process_matches(input_path, output_path, args.min_games)
        logger.info(f"Processed {count} matches -> {output_path}")
    
    elif args.task == 'synergy':
        count = compute_synergies(input_path, output_path, args.min_games)
        logger.info(f"Computed {count} synergies -> {output_path}")
    
    elif args.task == 'counter':
        count = compute_counters(input_path, output_path, args.min_games)
        logger.info(f"Computed {count} counters -> {output_path}")
    
    elif args.task == 'split':
        split_data(input_path, output_path, seed=args.seed)


if __name__ == '__main__':
    main()
