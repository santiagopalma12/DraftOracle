"""
FastAPI Main Application.

Entry point for the DraftOracle API.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import structlog

from config.settings import get_settings
from src.api.routes import draft_router, meta_router
from src.api.websocket import handle_draft_websocket
from src.db.session import create_tables

logger = structlog.get_logger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    logger.info("Starting DraftOracle API", version=settings.app_version)
    
    # Create database tables if needed
    try:
        await create_tables()
        logger.info("Database tables initialized")
    except Exception as e:
        logger.warning("Database initialization skipped", error=str(e))
    
    yield
    
    # Shutdown
    logger.info("Shutting down DraftOracle API")


# Create FastAPI app
app = FastAPI(
    title="DraftOracle API",
    description="""
# DraftOracle - AI Drafting Assistant for League of Legends

An AI-powered tool for esports draft analysis and recommendations.

## Features

- **Pick Recommendations**: Get optimal champion picks based on synergy, counters, and meta
- **Ban Recommendations**: Smart ban suggestions targeting opponent weaknesses
- **Draft Analysis**: Full draft analysis with win probability and matchup breakdown
- **Real-Time WebSocket**: Live draft updates and recommendations

## API Categories

- `/api/v1/draft/*` - Draft recommendations and analysis
- `/api/v1/meta/*` - Meta data, champions, synergies, counters
- `/ws/draft/{session_id}` - WebSocket for real-time drafting

## Authentication

Currently in development mode. Production will use API key authentication.
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(draft_router, prefix="/api/v1")
app.include_router(meta_router, prefix="/api/v1")


# WebSocket endpoint
@app.websocket("/ws/draft/{session_id}")
async def websocket_draft(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time draft sessions."""
    await handle_draft_websocket(websocket, session_id)


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """API root endpoint."""
    return {
        "name": "DraftOracle API",
        "version": settings.app_version,
        "status": "operational",
        "docs": "/docs"
    }


# Health check
@app.get("/health", tags=["health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(
        "Unhandled exception",
        path=request.url.path,
        error=str(exc)
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


def run():
    """Run the API server."""
    import uvicorn
    
    uvicorn.run(
        "src.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        log_level="info"
    )


if __name__ == "__main__":
    run()
