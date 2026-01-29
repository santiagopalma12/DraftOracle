"""
Riot Games Data Dragon Service.

Provides access to static League of Legends data including:
- Champion metadata and stats
- Patch version information
- Game assets
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

import httpx
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ChampionStats:
    """Champion base statistics."""
    hp: float
    hp_per_level: float
    mp: float
    mp_per_level: float
    armor: float
    armor_per_level: float
    magic_resist: float
    magic_resist_per_level: float
    attack_damage: float
    attack_damage_per_level: float
    attack_speed: float
    attack_speed_per_level: float
    attack_range: float
    move_speed: float


@dataclass
class Champion:
    """Champion data from Data Dragon."""
    id: str  # Internal ID (e.g., "Aatrox")
    key: str  # Numeric key (e.g., "266")
    name: str  # Display name (e.g., "Aatrox")
    title: str
    tags: list[str]  # ['Fighter', 'Tank']
    difficulty: int  # 1-10
    stats: ChampionStats
    partype: str  # Resource type (Mana, Energy, etc.)
    image_url: Optional[str] = None
    
    @property
    def is_melee(self) -> bool:
        """Check if champion is melee."""
        return self.stats.attack_range < 300
    
    @property
    def primary_role(self) -> str:
        """Get primary role tag."""
        return self.tags[0] if self.tags else "Unknown"


@dataclass 
class PatchInfo:
    """Patch version information."""
    version: str
    is_current: bool = False
    

class DataDragonError(Exception):
    """Exception raised for Data Dragon API errors."""
    pass


class DataDragonService:
    """
    Service for fetching static LoL data from Riot's Data Dragon.
    
    Data Dragon provides:
    - Champion metadata (names, stats, tags)
    - Item data
    - Rune data
    - Patch version information
    
    Note: Data Dragon updates are not immediate after patches.
    """
    
    BASE_URL = "https://ddragon.leagueoflegends.com"
    CDN_URL = f"{BASE_URL}/cdn"
    
    def __init__(self, timeout: float = 15.0):
        """
        Initialize Data Dragon service.
        
        Args:
            timeout: Request timeout in seconds
        """
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._version_cache: Optional[str] = None
        self._champions_cache: dict[str, Champion] = {}
    
    async def __aenter__(self) -> "DataDragonService":
        """Async context manager entry."""
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    @property
    def client(self) -> httpx.AsyncClient:
        """Get HTTP client."""
        if self._client is None:
            raise RuntimeError(
                "DataDragonService must be used as async context manager"
            )
        return self._client
    
    async def get_versions(self) -> list[str]:
        """
        Get all available patch versions.
        
        Returns:
            List of version strings, newest first
        """
        try:
            response = await self.client.get(f"{self.BASE_URL}/api/versions.json")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            raise DataDragonError(f"Failed to fetch versions: {e}")
    
    async def get_latest_version(self) -> str:
        """
        Get the latest patch version.
        
        Returns:
            Latest version string (e.g., "26.02.1")
        """
        if self._version_cache:
            return self._version_cache
        
        versions = await self.get_versions()
        self._version_cache = versions[0]
        logger.info("Fetched latest version", version=self._version_cache)
        return self._version_cache
    
    async def get_champions(
        self,
        version: Optional[str] = None,
        language: str = "en_US"
    ) -> dict[str, Champion]:
        """
        Get all champions for a patch version.
        
        Args:
            version: Patch version (defaults to latest)
            language: Language code
            
        Returns:
            Dict mapping champion ID to Champion data
        """
        if not version:
            version = await self.get_latest_version()
        
        cache_key = f"{version}_{language}"
        if cache_key in self._champions_cache:
            return self._champions_cache
        
        url = f"{self.CDN_URL}/{version}/data/{language}/champion.json"
        
        try:
            response = await self.client.get(url)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as e:
            raise DataDragonError(f"Failed to fetch champions: {e}")
        
        champions = {}
        for champ_id, champ_data in data.get("data", {}).items():
            champion = self._parse_champion(champ_data, version)
            champions[champ_id] = champion
        
        self._champions_cache = champions
        logger.info("Fetched champions", count=len(champions), version=version)
        return champions
    
    async def get_champion_details(
        self,
        champion_id: str,
        version: Optional[str] = None,
        language: str = "en_US"
    ) -> Champion:
        """
        Get detailed champion data.
        
        Args:
            champion_id: Champion ID (e.g., "Aatrox")
            version: Patch version
            language: Language code
            
        Returns:
            Detailed champion data
        """
        if not version:
            version = await self.get_latest_version()
        
        url = f"{self.CDN_URL}/{version}/data/{language}/champion/{champion_id}.json"
        
        try:
            response = await self.client.get(url)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as e:
            raise DataDragonError(f"Failed to fetch champion {champion_id}: {e}")
        
        champ_data = data.get("data", {}).get(champion_id)
        if not champ_data:
            raise DataDragonError(f"Champion not found: {champion_id}")
        
        return self._parse_champion(champ_data, version)
    
    async def get_champion_by_key(
        self,
        key: str,
        version: Optional[str] = None
    ) -> Optional[Champion]:
        """
        Get champion by numeric key.
        
        Args:
            key: Numeric champion key (e.g., "266" for Aatrox)
            version: Patch version
            
        Returns:
            Champion data or None if not found
        """
        champions = await self.get_champions(version)
        
        for champion in champions.values():
            if champion.key == key:
                return champion
        
        return None
    
    async def sync_all_champions(
        self,
        version: Optional[str] = None
    ) -> list[Champion]:
        """
        Fetch all champions with full details.
        
        Useful for initial database seeding.
        
        Args:
            version: Patch version
            
        Returns:
            List of all champions
        """
        champions = await self.get_champions(version)
        return list(champions.values())
    
    def get_champion_image_url(
        self,
        champion_id: str,
        version: str,
        image_type: str = "square"
    ) -> str:
        """
        Get champion image URL.
        
        Args:
            champion_id: Champion ID
            version: Patch version
            image_type: 'square', 'loading', or 'splash'
            
        Returns:
            Image URL
        """
        if image_type == "square":
            return f"{self.CDN_URL}/{version}/img/champion/{champion_id}.png"
        elif image_type == "loading":
            return f"{self.CDN_URL}/img/champion/loading/{champion_id}_0.jpg"
        elif image_type == "splash":
            return f"{self.CDN_URL}/img/champion/splash/{champion_id}_0.jpg"
        else:
            raise ValueError(f"Invalid image type: {image_type}")
    
    def _parse_champion(self, data: dict[str, Any], version: str) -> Champion:
        """Parse champion data from API response."""
        stats_data = data.get("stats", {})
        
        stats = ChampionStats(
            hp=stats_data.get("hp", 0),
            hp_per_level=stats_data.get("hpperlevel", 0),
            mp=stats_data.get("mp", 0),
            mp_per_level=stats_data.get("mpperlevel", 0),
            armor=stats_data.get("armor", 0),
            armor_per_level=stats_data.get("armorperlevel", 0),
            magic_resist=stats_data.get("spellblock", 0),
            magic_resist_per_level=stats_data.get("spellblockperlevel", 0),
            attack_damage=stats_data.get("attackdamage", 0),
            attack_damage_per_level=stats_data.get("attackdamageperlevel", 0),
            attack_speed=stats_data.get("attackspeed", 0),
            attack_speed_per_level=stats_data.get("attackspeedperlevel", 0),
            attack_range=stats_data.get("attackrange", 0),
            move_speed=stats_data.get("movespeed", 0)
        )
        
        image_url = None
        if "image" in data:
            image_url = self.get_champion_image_url(data["id"], version)
        
        return Champion(
            id=data.get("id", ""),
            key=data.get("key", ""),
            name=data.get("name", ""),
            title=data.get("title", ""),
            tags=data.get("tags", []),
            difficulty=data.get("info", {}).get("difficulty", 5),
            stats=stats,
            partype=data.get("partype", "Mana"),
            image_url=image_url
        )


# Utility functions for standalone use
async def get_current_patch_version() -> str:
    """Get current patch version."""
    async with DataDragonService() as service:
        return await service.get_latest_version()


async def get_all_champions() -> list[Champion]:
    """Get all champions for current patch."""
    async with DataDragonService() as service:
        return await service.sync_all_champions()
