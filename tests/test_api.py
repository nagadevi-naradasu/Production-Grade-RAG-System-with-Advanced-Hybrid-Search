"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.mark.slow
class TestAPI:
    """Test API endpoints (requires models to be loaded)."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        from src.api.main import app
        return TestClient(app)
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
    
    def test_config_endpoint(self, client):
        """Test configuration endpoint."""
        response = client.get("/api/config")
        assert response.status_code == 200
        data = response.json()
        assert "config" in data
    
    def test_query_endpoint_validation(self, client):
        """Test query endpoint input validation."""
        # Empty query should fail
        response = client.post("/api/query", json={"query": ""})
        assert response.status_code == 422  # Validation error
        
        # Valid query structure
        response = client.post("/api/query", json={
            "query": "What is RAG?",
            "final_top_k": 5
        })
        # May fail if models not loaded, but structure should be valid
        assert response.status_code in [200, 503]
    
    def test_query_endpoint_response_format(self, client):
        """Test query endpoint response format."""
        response = client.post("/api/query", json={
            "query": "What is RAG?",
            "final_top_k": 3
        })
        
        if response.status_code == 200:
            data = response.json()
            assert "query" in data
            assert "sources" in data
            assert "metadata" in data
            assert isinstance(data["sources"], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
