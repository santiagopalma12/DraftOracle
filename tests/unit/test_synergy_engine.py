"""
Unit Tests for Synergy Engine.

Tests the synergy computation logic and Wilson confidence intervals.
"""
import pytest
from src.services.synergy_engine import SynergyEngine, SynergyResult


class TestSynergyEngine:
    """Test suite for SynergyEngine."""
    
    @pytest.fixture
    def engine(self) -> SynergyEngine:
        """Create a synergy engine instance."""
        return SynergyEngine(min_games=30, z_score=1.96)
    
    def test_compute_synergy_insufficient_games(self, engine: SynergyEngine):
        """Test that insufficient games returns zero confidence."""
        delta, score, confidence = engine.compute_synergy_score(
            wins_together=10,
            games_together=20,  # Less than min_games (30)
            champ_1_win_rate=0.50,
            champ_2_win_rate=0.52
        )
        
        assert delta == 0.0
        assert score == 0.0
        assert confidence == 0.0
    
    def test_compute_synergy_positive(self, engine: SynergyEngine):
        """Test positive synergy computation."""
        delta, score, confidence = engine.compute_synergy_score(
            wins_together=45,
            games_together=75,
            champ_1_win_rate=0.50,
            champ_2_win_rate=0.52
        )
        
        expected_win_rate = (0.50 + 0.52) / 2  # 0.51
        actual_win_rate = 45 / 75  # 0.60
        
        assert delta > 0, "Synergy delta should be positive"
        assert delta == pytest.approx(actual_win_rate - expected_win_rate, abs=0.01)
        assert score > 0, "Synergy score should be positive"
        assert 0 <= confidence <= 1, "Confidence should be between 0 and 1"
    
    def test_compute_synergy_negative(self, engine: SynergyEngine):
        """Test negative synergy (anti-synergy) computation."""
        delta, score, confidence = engine.compute_synergy_score(
            wins_together=30,
            games_together=75,
            champ_1_win_rate=0.50,
            champ_2_win_rate=0.52
        )
        
        expected_win_rate = 0.51
        actual_win_rate = 30 / 75  # 0.40
        
        assert delta < 0, "Synergy delta should be negative (anti-synergy)"
        assert score < 0, "Synergy score should be negative"
    
    def test_compute_synergy_neutral(self, engine: SynergyEngine):
        """Test neutral synergy when actual equals expected."""
        delta, score, confidence = engine.compute_synergy_score(
            wins_together=38,  # ~50.67% win rate
            games_together=75,
            champ_1_win_rate=0.50,
            champ_2_win_rate=0.51
        )
        
        # Should be close to zero
        assert abs(delta) < 0.05, "Delta should be close to zero"
    
    def test_wilson_confidence_zero_games(self, engine: SynergyEngine):
        """Test Wilson confidence with zero games."""
        confidence = engine._wilson_confidence(0, 0)
        assert confidence == 0.0
    
    def test_wilson_confidence_high_sample(self, engine: SynergyEngine):
        """Test Wilson confidence increases with sample size."""
        conf_low = engine._wilson_confidence(50, 100)
        conf_high = engine._wilson_confidence(500, 1000)
        
        # Higher sample size should give higher confidence
        assert conf_high > conf_low
    
    def test_compute_team_synergy(self, engine: SynergyEngine):
        """Test team synergy computation."""
        synergy_matrix = {
            (1, 2): 0.5,
            (1, 3): 0.3,
            (1, 4): 0.2,
            (1, 5): 0.4,
            (2, 3): -0.1,
            (2, 4): 0.6,
            (2, 5): 0.3,
            (3, 4): 0.1,
            (3, 5): 0.2,
            (4, 5): 0.5
        }
        
        team = [1, 2, 3, 4, 5]
        total_synergy = engine.compute_team_synergy(synergy_matrix, team)
        
        # Expected: average of all pair synergies
        expected = (0.5 + 0.3 + 0.2 + 0.4 + (-0.1) + 0.6 + 0.3 + 0.1 + 0.2 + 0.5) / 10
        assert total_synergy == pytest.approx(expected, abs=0.01)
    
    def test_compute_team_synergy_insufficient_picks(self, engine: SynergyEngine):
        """Test team synergy with less than 5 picks."""
        synergy_matrix = {}
        team = [1, 2, 3]  # Only 3 picks
        
        # Should handle gracefully
        total_synergy = engine.compute_team_synergy(synergy_matrix, team)
        assert total_synergy == 0.0
    
    def test_synergy_score_bounds(self, engine: SynergyEngine):
        """Test that synergy score is bounded to [-1, 1]."""
        # Extreme positive case
        _, score_high, _ = engine.compute_synergy_score(
            wins_together=100,
            games_together=100,  # 100% win rate
            champ_1_win_rate=0.30,
            champ_2_win_rate=0.30
        )
        assert score_high <= 1.0
        
        # Extreme negative case
        _, score_low, _ = engine.compute_synergy_score(
            wins_together=0,
            games_together=100,  # 0% win rate
            champ_1_win_rate=0.70,
            champ_2_win_rate=0.70
        )
        assert score_low >= -1.0


class TestSynergyResult:
    """Test SynergyResult dataclass methods."""
    
    def test_is_positive_synergy(self):
        """Test is_positive_synergy property."""
        positive = SynergyResult(
            champion_1_id=1, champion_1_name="A",
            champion_2_id=2, champion_2_name="B",
            games_together=100, wins_together=60,
            win_rate=0.6, expected_win_rate=0.5,
            synergy_delta=0.1, synergy_score=0.5,
            confidence=0.8
        )
        assert positive.is_positive_synergy is True
        
        negative = SynergyResult(
            champion_1_id=1, champion_1_name="A",
            champion_2_id=2, champion_2_name="B",
            games_together=100, wins_together=40,
            win_rate=0.4, expected_win_rate=0.5,
            synergy_delta=-0.1, synergy_score=-0.5,
            confidence=0.8
        )
        assert negative.is_positive_synergy is False
    
    def test_is_significant(self):
        """Test is_significant property."""
        significant = SynergyResult(
            champion_1_id=1, champion_1_name="A",
            champion_2_id=2, champion_2_name="B",
            games_together=100, wins_together=60,
            win_rate=0.6, expected_win_rate=0.5,
            synergy_delta=0.1, synergy_score=0.5,
            confidence=0.8  # > 0.7
        )
        assert significant.is_significant is True
        
        not_significant = SynergyResult(
            champion_1_id=1, champion_1_name="A",
            champion_2_id=2, champion_2_name="B",
            games_together=25,  # < 30
            wins_together=15,
            win_rate=0.6, expected_win_rate=0.5,
            synergy_delta=0.1, synergy_score=0.5,
            confidence=0.5  # < 0.7
        )
        assert not_significant.is_significant is False
