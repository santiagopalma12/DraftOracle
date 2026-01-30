"""
WebSocket Real-Time Draft Handler.

Provides real-time draft updates and recommendations via WebSocket.
"""
import json
from datetime import datetime
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError
import structlog

from src.services.draft_optimizer import DraftOptimizer, DraftState, DraftSide
from src.services.synergy_engine import SynergyEngine
from src.services.counter_engine import CounterEngine

logger = structlog.get_logger(__name__)


class DraftSessionManager:
    """Manages active draft WebSocket sessions."""
    
    def __init__(self):
        self.active_sessions: dict[str, set[WebSocket]] = {}
        self.draft_states: dict[str, DraftState] = {}
        
    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        """Connect a WebSocket to a draft session."""
        await websocket.accept()
        
        if session_id not in self.active_sessions:
            self.active_sessions[session_id] = set()
            self.draft_states[session_id] = DraftState()
        
        self.active_sessions[session_id].add(websocket)
        logger.info("WebSocket connected", session_id=session_id)
        
        # Send current state to newly connected client
        await self._send_state(websocket, session_id)
    
    async def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        """Disconnect a WebSocket from a draft session."""
        if session_id in self.active_sessions:
            self.active_sessions[session_id].discard(websocket)
            
            # Clean up empty sessions
            if not self.active_sessions[session_id]:
                del self.active_sessions[session_id]
                if session_id in self.draft_states:
                    del self.draft_states[session_id]
        
        logger.info("WebSocket disconnected", session_id=session_id)
    
    async def broadcast(self, session_id: str, message: dict) -> None:
        """Broadcast message to all clients in a session."""
        if session_id in self.active_sessions:
            disconnected = []
            
            for websocket in self.active_sessions[session_id]:
                try:
                    await websocket.send_json(message)
                except Exception:
                    disconnected.append(websocket)
            
            # Clean up disconnected clients
            for ws in disconnected:
                self.active_sessions[session_id].discard(ws)
    
    async def _send_state(self, websocket: WebSocket, session_id: str) -> None:
        """Send current draft state to a client."""
        state = self.draft_states.get(session_id)
        if state:
            await websocket.send_json({
                "type": "state",
                "data": {
                    "blue_picks": state.blue_picks,
                    "red_picks": state.red_picks,
                    "blue_bans": state.blue_bans,
                    "red_bans": state.red_bans,
                    "phase": state.current_phase.value
                }
            })
    
    def get_state(self, session_id: str) -> Optional[DraftState]:
        """Get draft state for a session."""
        return self.draft_states.get(session_id)
    
    def update_state(
        self,
        session_id: str,
        action: str,
        side: str,
        champion_id: int,
        role: Optional[str] = None
    ) -> None:
        """Update draft state with a pick or ban."""
        state = self.draft_states.get(session_id)
        if not state:
            state = DraftState()
            self.draft_states[session_id] = state
        
        if action == "pick":
            if side == "blue":
                state.blue_picks.append(champion_id)
                if role:
                    state.blue_roles[role] = champion_id
            else:
                state.red_picks.append(champion_id)
                if role:
                    state.red_roles[role] = champion_id
        
        elif action == "ban":
            if side == "blue":
                state.blue_bans.append(champion_id)
            else:
                state.red_bans.append(champion_id)


# Global session manager
manager = DraftSessionManager()


async def handle_draft_websocket(
    websocket: WebSocket,
    session_id: str
) -> None:
    """
    Handle WebSocket connection for real-time draft.
    
    Message types:
    - pick: {type: "pick", side: "blue|red", champion_id: int, role: str}
    - ban: {type: "ban", side: "blue|red", champion_id: int}
    - request_recommendations: {type: "request_recommendations", side: "blue|red", role: str}
    - reset: {type: "reset"}
    """
    await manager.connect(session_id, websocket)
    
    # Create optimizer for this session
    optimizer = DraftOptimizer(SynergyEngine(), CounterEngine())
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_json()
            message_type = data.get("type")
            
            logger.debug("Received WebSocket message", type=message_type, session_id=session_id)
            
            if message_type == "pick":
                await handle_pick(session_id, data, optimizer)
            
            elif message_type == "ban":
                await handle_ban(session_id, data, optimizer)
            
            elif message_type == "request_recommendations":
                await handle_recommendation_request(
                    session_id,
                    websocket,
                    data,
                    optimizer
                )
            
            elif message_type == "reset":
                manager.draft_states[session_id] = DraftState()
                await manager.broadcast(session_id, {
                    "type": "state_reset",
                    "timestamp": datetime.utcnow().isoformat()
                })
            
            elif message_type == "ping":
                await websocket.send_json({
                    "type": "pong",
                    "timestamp": datetime.utcnow().isoformat()
                })
            
            else:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Unknown message type: {message_type}"
                })
    
    except WebSocketDisconnect:
        await manager.disconnect(session_id, websocket)
    except Exception as e:
        logger.error("WebSocket error", error=str(e), session_id=session_id)
        await manager.disconnect(session_id, websocket)


async def handle_pick(
    session_id: str,
    data: dict,
    optimizer: DraftOptimizer
) -> None:
    """Handle a pick action."""
    side = data.get("side")
    champion_id = data.get("champion_id")
    role = data.get("role")
    
    if not all([side, champion_id]):
        return
    
    # Update state
    manager.update_state(session_id, "pick", side, champion_id, role)
    
    # Broadcast update
    await manager.broadcast(session_id, {
        "type": "pick_made",
        "side": side,
        "champion_id": champion_id,
        "role": role,
        "timestamp": datetime.utcnow().isoformat()
    })
    
    # Send updated state
    state = manager.get_state(session_id)
    if state:
        await manager.broadcast(session_id, {
            "type": "state",
            "data": {
                "blue_picks": state.blue_picks,
                "red_picks": state.red_picks,
                "blue_bans": state.blue_bans,
                "red_bans": state.red_bans,
                "phase": state.current_phase.value
            }
        })


async def handle_ban(
    session_id: str,
    data: dict,
    optimizer: DraftOptimizer
) -> None:
    """Handle a ban action."""
    side = data.get("side")
    champion_id = data.get("champion_id")
    
    if not all([side, champion_id]):
        return
    
    # Update state
    manager.update_state(session_id, "ban", side, champion_id)
    
    # Broadcast update
    await manager.broadcast(session_id, {
        "type": "ban_made",
        "side": side,
        "champion_id": champion_id,
        "timestamp": datetime.utcnow().isoformat()
    })


async def handle_recommendation_request(
    session_id: str,
    websocket: WebSocket,
    data: dict,
    optimizer: DraftOptimizer
) -> None:
    """Handle recommendation request."""
    side = data.get("side")
    role = data.get("role")
    player_id = data.get("player_id")
    
    state = manager.get_state(session_id)
    if not state:
        await websocket.send_json({
            "type": "error",
            "message": "No draft state found"
        })
        return
    
    # Note: In production, this would use a real database session
    # For now, send a placeholder response
    await websocket.send_json({
        "type": "recommendations",
        "side": side,
        "role": role,
        "recommendations": [
            {
                "champion_id": 1,
                "champion_name": "Example Champion",
                "score": 0.85,
                "reasoning": ["Strong meta pick", "Good synergy"]
            }
        ],
        "timestamp": datetime.utcnow().isoformat()
    })
