from functools import lru_cache
from typing import Optional
from types import SimpleNamespace
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # GRID - Use api-op.grid.gg (Open Platform) not api.grid.gg
    grid_api_key: str = Field(..., alias="GRID_API_KEY")
    grid_api_url: str = Field("https://api-op.grid.gg/central-data/graphql", alias="GRID_API_URL")
    grid_stats_url: str = Field("https://api-op.grid.gg/statistics-feed/graphql", alias="GRID_STATS_URL")
    
    # Database
    database_url: str = Field("postgresql+asyncpg://postgres:postgres@localhost:5432/draftoracle", alias="DATABASE_URL")
    redis_url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10
    
    # App
    api_host: str = "0.0.0.0"
    api_port: int = Field(8000, alias="API_PORT")
    api_reload: bool = False
    api_cors_origins: list[str] = ["*"]
    
    app_version: str = "1.0.0"
    env: str = Field("development", alias="ENV")
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    @property
    def grid(self):
        return SimpleNamespace(api_key=self.grid_api_key, api_url=self.grid_api_url)
        
    @property
    def database(self):
        return SimpleNamespace(
            url=self.database_url,
            redis_url=self.redis_url,
            echo=self.db_echo,
            pool_size=self.db_pool_size,
            max_overflow=self.db_max_overflow
        )
        
    @property
    def api(self):
        return SimpleNamespace(
            host=self.api_host,
            port=self.api_port,
            reload=self.api_reload,
            cors_origins=self.api_cors_origins
        )

@lru_cache
def get_settings() -> Settings:
    return Settings()
