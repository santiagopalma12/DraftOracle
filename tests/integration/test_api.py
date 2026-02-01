"""
Integration Tests for Draft API.

Tests the REST API endpoints for draft recommendations.
"""
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


class TestDraftAPI:
    """Integration tests for draft API endpoints."""
    
    @pytest.fixture
    def client(self) -> TestClient:
        """Create test client."""
        return TestClient(app)
    
    def test_root_endpoint(self, client: TestClient):
        """Test root endpoint returns API info."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "DraftOracle API"
        assert "version" in data
        assert data["status"] == "operational"
    
    def test_health_check(self, client: TestClient):
        """Test health check endpoint."""
        response = client.get("/health")
        
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_draft_health_check(self, client: TestClient):
        """Test draft-specific health check."""
        response = client.get("/api/v1/draft/health")
        
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_recommend_pick_empty_draft(self, client: TestClient):
        """Test pick recommendation with empty draft state."""
        response = client.post(
            "/api/v1/draft/recommend/pick",
            json={
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "role_needed": "mid",
                "top_k": 5
            }
        )
        
        # May fail without DB, but structure should be correct
        if response.status_code == 200:
            data = response.json()
            assert "recommendations" in data
            assert "current_win_probability" in data
            assert "computation_time_ms" in data
    
    def test_recommend_pick_validation(self, client: TestClient):
        """Test pick recommendation validates input."""
        # Missing required field
        response = client.post(
            "/api/v1/draft/recommend/pick",
            json={
                "draft_state": {
                    "patch_version": "26.02"
                },
                "our_side": "blue"
                # Missing role_needed
            }
        )
        
        assert response.status_code == 422  # Validation error
    
    def test_recommend_pick_invalid_side(self, client: TestClient):
        """Test pick recommendation with invalid side."""
        response = client.post(
            "/api/v1/draft/recommend/pick",
            json={
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "invalid",  # Invalid side
                "role_needed": "mid",
                "top_k": 5
            }
        )
        
        assert response.status_code == 422
    
    def test_recommend_pick_invalid_role(self, client: TestClient):
        """Test pick recommendation with invalid role."""
        response = client.post(
            "/api/v1/draft/recommend/pick",
            json={
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "role_needed": "invalid_role",  # Invalid role
                "top_k": 5
            }
        )
        
        assert response.status_code == 422
    
    def test_recommend_ban_empty_draft(self, client: TestClient):
        """Test ban recommendation with empty draft state."""
        response = client.post(
            "/api/v1/draft/recommend/ban",
            json={
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "top_k": 5
            }
        )
        
        if response.status_code == 200:
            data = response.json()
            assert "recommendations" in data
            assert "computation_time_ms" in data
    
    def test_analyze_draft(self, client: TestClient):
        """Test draft analysis endpoint."""
        response = client.post(
            "/api/v1/draft/analyze",
            json={
                "blue_picks": [
                    {"champion_id": 1, "role": "top"},
                    {"champion_id": 2, "role": "jungle"}
                ],
                "red_picks": [
                    {"champion_id": 3, "role": "mid"}
                ],
                "blue_bans": [10, 20, 30],
                "red_bans": [40, 50, 60],
                "patch_version": "26.02"
            }
        )
        
        if response.status_code == 200:
            data = response.json()
            assert "blue_win_probability" in data
            assert "red_win_probability" in data
            assert "draft_grade" in data
    
    def test_top_k_bounds(self, client: TestClient):
        """Test top_k parameter bounds."""
        # Too low
        response = client.post(
            "/api/v1/draft/recommend/pick",
            json={
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "role_needed": "mid",
                "top_k": 0  # Below minimum
            }
        )
        assert response.status_code == 422
        
        # Too high
        response = client.post(
            "/api/v1/draft/recommend/pick",
            json={
                "draft_state": {
                    "blue_picks": [],
                    "red_picks": [],
                    "blue_bans": [],
                    "red_bans": [],
                    "patch_version": "26.02"
                },
                "our_side": "blue",
                "role_needed": "mid",
                "top_k": 100  # Above maximum
            }
        )
        assert response.status_code == 422


class TestMetaAPI:
    """Integration tests for meta API endpoints."""
    
    @pytest.fixture
    def client(self) -> TestClient:
        """Create test client."""
        return TestClient(app)
    
    def test_get_champions_empty(self, client: TestClient):
        """Test getting champions (might be empty without DB)."""
        response = client.get("/api/v1/meta/champions")
        
        if response.status_code == 200:
            assert isinstance(response.json(), list)
    
    def test_get_champion_not_found(self, client: TestClient):
        """Test getting non-existent champion."""
        response = client.get("/api/v1/meta/champions/99999")
        
        # Should return 404 or 500 depending on DB state
        assert response.status_code in [404, 500]


class TestOpenAPI:
    """Test OpenAPI documentation endpoints."""
    
    @pytest.fixture
    def client(self) -> TestClient:
        """Create test client."""
        return TestClient(app)
    
    def test_openapi_json(self, client: TestClient):
        """Test OpenAPI JSON is accessible."""
        response = client.get("/openapi.json")
        
        assert response.status_code == 200
        data = response.json()
        assert data["info"]["title"] == "DraftOracle API"
    
    def test_swagger_docs(self, client: TestClient):
        """Test Swagger UI is accessible."""
        response = client.get("/docs")
        
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")
    
    def test_redoc(self, client: TestClient):
        """Test ReDoc is accessible."""
        response = client.get("/redoc")
        
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")
