"""
Win Probability Predictor Model.

Deep neural network for predicting draft win probability.
Uses champion embeddings, team compositions, and contextual features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for draft sequence."""
    
    def __init__(self, d_model: int, max_len: int = 20, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TeamEncoder(nn.Module):
    """
    Encodes a team composition into a fixed-size vector.
    
    Uses self-attention to capture champion interactions
    and role-specific features.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        # Role embedding (Top=1, Jungle=2, Mid=3, ADC=4, Support=5)
        self.role_embedding = nn.Embedding(6, embedding_dim, padding_idx=0)
        
        # Position encoding for pick order
        self.pos_encoding = PositionalEncoding(embedding_dim, max_len=5, dropout=dropout)
        
        # Self-attention layers
        self.attention_layers = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True
            ),
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim)
        )
        
        # Aggregation
        self.aggregation = nn.Sequential(
            nn.Linear(embedding_dim * 5, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )
    
    def forward(
        self,
        champion_embeddings: torch.Tensor,
        role_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode team composition.
        
        Args:
            champion_embeddings: [batch, 5, embedding_dim]
            role_ids: [batch, 5] role indices
            
        Returns:
            Team encoding [batch, embedding_dim]
        """
        batch_size = champion_embeddings.size(0)
        
        # Add role information
        if role_ids is not None:
            role_emb = self.role_embedding(role_ids)
            x = champion_embeddings + role_emb
        else:
            x = champion_embeddings
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Self-attention
        attended = self.attention_layers(x)
        
        # Flatten and aggregate
        flattened = attended.view(batch_size, -1)
        team_encoding = self.aggregation(flattened)
        
        return team_encoding


class CrossTeamAttention(nn.Module):
    """
    Cross-attention between two teams for matchup analysis.
    
    Captures interactions between champions on opposing teams
    to model counter relationships.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        team1_emb: torch.Tensor,
        team2_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply cross-attention between teams.
        
        Args:
            team1_emb: [batch, 5, embedding_dim]
            team2_emb: [batch, 5, embedding_dim]
            
        Returns:
            Updated embeddings for both teams
        """
        # Team 1 attends to Team 2
        attn_out1, _ = self.cross_attention(
            query=team1_emb,
            key=team2_emb,
            value=team2_emb
        )
        team1_updated = self.norm1(team1_emb + attn_out1)
        team1_updated = team1_updated + self.ffn(team1_updated)
        team1_updated = self.norm2(team1_updated)
        
        # Team 2 attends to Team 1
        attn_out2, _ = self.cross_attention(
            query=team2_emb,
            key=team1_emb,
            value=team1_emb
        )
        team2_updated = self.norm1(team2_emb + attn_out2)
        team2_updated = team2_updated + self.ffn(team2_updated)
        team2_updated = self.norm2(team2_updated)
        
        return team1_updated, team2_updated


class WinProbabilityPredictor(nn.Module):
    """
    Main model for predicting draft win probability.
    
    Architecture:
    1. Champion embeddings (frozen or fine-tuned)
    2. Team encoding with self-attention
    3. Cross-team attention for matchup modeling
    4. Contextual features (meta, player pools, etc.)
    5. Final prediction head
    
    Trained with binary cross-entropy loss on match outcomes.
    """
    
    def __init__(
        self,
        num_champions: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_encoder_layers: int = 4,
        num_cross_layers: int = 2,
        dropout: float = 0.1,
        pretrained_embeddings: Optional[torch.Tensor] = None
    ):
        """
        Initialize win probability predictor.
        
        Args:
            num_champions: Total number of champions
            embedding_dim: Embedding dimension
            hidden_dim: Hidden layer dimension
            num_heads: Attention heads
            num_encoder_layers: Team encoder layers
            num_cross_layers: Cross-attention layers
            dropout: Dropout rate
            pretrained_embeddings: Optional pretrained embeddings
        """
        super().__init__()
        
        self.num_champions = num_champions
        self.embedding_dim = embedding_dim
        
        # Champion embedding layer
        if pretrained_embeddings is not None:
            self.champion_embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings,
                freeze=False,
                padding_idx=0
            )
        else:
            self.champion_embedding = nn.Embedding(
                num_champions + 1,  # +1 for padding
                embedding_dim,
                padding_idx=0
            )
        
        # Team encoders (shared weights for both teams)
        self.team_encoder = TeamEncoder(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            dropout=dropout
        )
        
        # Cross-team attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossTeamAttention(embedding_dim, num_heads, dropout)
            for _ in range(num_cross_layers)
        ])
        
        # Contextual feature processors
        self.meta_processor = nn.Sequential(
            nn.Linear(10, 64),  # Meta features: pick/ban rates, tier, etc.
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        self.player_processor = nn.Sequential(
            nn.Linear(25, 64),  # Player features: comfort, recent form, etc.
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        self.matchup_processor = nn.Sequential(
            nn.Linear(25, 64),  # Lane matchup features
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # Feature fusion
        fusion_input_dim = embedding_dim * 2 + 32 * 3 + embedding_dim  # teams + context + diff
        
        self.feature_fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Prediction head
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # Auxiliary heads for multi-task learning
        self.lane_outcome_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 5)  # 5 lanes
        )
        
        self.game_length_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 3)  # Short/Medium/Long
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                if not hasattr(module, '_pretrained'):
                    nn.init.normal_(module.weight, mean=0, std=0.02)
                    if module.padding_idx is not None:
                        module.weight.data[module.padding_idx].zero_()
    
    def forward(
        self,
        blue_champions: torch.Tensor,
        red_champions: torch.Tensor,
        blue_roles: Optional[torch.Tensor] = None,
        red_roles: Optional[torch.Tensor] = None,
        meta_features: Optional[torch.Tensor] = None,
        player_features: Optional[torch.Tensor] = None,
        matchup_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict win probability.
        
        Args:
            blue_champions: Blue team champion IDs [batch, 5]
            red_champions: Red team champion IDs [batch, 5]
            blue_roles: Blue team role indices [batch, 5]
            red_roles: Red team role indices [batch, 5]
            meta_features: Meta context [batch, 10]
            player_features: Player context [batch, 25]
            matchup_features: Matchup context [batch, 25]
            
        Returns:
            Dictionary with predictions
        """
        batch_size = blue_champions.size(0)
        device = blue_champions.device
        
        # Get champion embeddings
        blue_emb = self.champion_embedding(blue_champions)  # [batch, 5, emb_dim]
        red_emb = self.champion_embedding(red_champions)
        
        # Apply cross-attention for matchup modeling
        for cross_layer in self.cross_attention_layers:
            blue_emb, red_emb = cross_layer(blue_emb, red_emb)
        
        # Encode teams
        blue_encoding = self.team_encoder(blue_emb, blue_roles)
        red_encoding = self.team_encoder(red_emb, red_roles)
        
        # Team difference (key signal for prediction)
        team_diff = blue_encoding - red_encoding
        
        # Process contextual features
        context_features = []
        
        if meta_features is not None:
            meta_proc = self.meta_processor(meta_features)
            context_features.append(meta_proc)
        else:
            context_features.append(torch.zeros(batch_size, 32, device=device))
        
        if player_features is not None:
            player_proc = self.player_processor(player_features)
            context_features.append(player_proc)
        else:
            context_features.append(torch.zeros(batch_size, 32, device=device))
        
        if matchup_features is not None:
            matchup_proc = self.matchup_processor(matchup_features)
            context_features.append(matchup_proc)
        else:
            context_features.append(torch.zeros(batch_size, 32, device=device))
        
        # Concatenate all features
        combined = torch.cat([
            blue_encoding,
            red_encoding,
            *context_features,
            team_diff
        ], dim=-1)
        
        # Fuse features
        fused = self.feature_fusion(combined)
        
        # Main prediction
        win_logit = self.prediction_head(fused).squeeze(-1)
        win_prob = torch.sigmoid(win_logit)
        
        # Auxiliary predictions
        lane_logits = self.lane_outcome_head(torch.cat([blue_encoding, red_encoding], dim=-1))
        length_logits = self.game_length_head(torch.cat([blue_encoding, red_encoding], dim=-1))
        
        return {
            'win_probability': win_prob,
            'win_logit': win_logit,
            'lane_advantage_logits': lane_logits,  # [batch, 5] - positive = blue advantage
            'game_length_logits': length_logits,   # [batch, 3]
            'blue_encoding': blue_encoding,
            'red_encoding': red_encoding,
            'team_difference': team_diff
        }
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        lane_weight: float = 0.2,
        length_weight: float = 0.1
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Model outputs
            labels: Ground truth labels
            lane_weight: Weight for lane outcome loss
            length_weight: Weight for game length loss
            
        Returns:
            Dictionary with loss components
        """
        # Main win prediction loss (BCE)
        win_loss = F.binary_cross_entropy_with_logits(
            outputs['win_logit'],
            labels['win'].float()
        )
        
        total_loss = win_loss
        losses = {'win_loss': win_loss}
        
        # Lane outcome auxiliary loss (optional)
        if 'lane_outcomes' in labels:
            lane_loss = F.binary_cross_entropy_with_logits(
                outputs['lane_advantage_logits'],
                labels['lane_outcomes'].float()
            )
            total_loss = total_loss + lane_weight * lane_loss
            losses['lane_loss'] = lane_loss
        
        # Game length auxiliary loss (optional)
        if 'game_length' in labels:
            length_loss = F.cross_entropy(
                outputs['game_length_logits'],
                labels['game_length']
            )
            total_loss = total_loss + length_weight * length_loss
            losses['length_loss'] = length_loss
        
        losses['total_loss'] = total_loss
        return losses


class DraftSequencePredictor(nn.Module):
    """
    Autoregressive model for predicting optimal draft sequences.
    
    Given partial draft state, predicts the next best pick
    while optimizing for final win probability.
    """
    
    def __init__(
        self,
        num_champions: int,
        embedding_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_champions = num_champions
        self.embedding_dim = embedding_dim
        
        # Embeddings
        self.champion_embedding = nn.Embedding(
            num_champions + 3,  # +padding, +mask, +start
            embedding_dim,
            padding_idx=0
        )
        self.start_token = num_champions + 1
        self.mask_token = num_champions + 2
        
        # Side embedding (1=blue_pick, 2=red_pick, 3=blue_ban, 4=red_ban)
        self.action_embedding = nn.Embedding(5, embedding_dim, padding_idx=0)
        
        # Positional embedding (20 positions: 10 bans + 10 picks)
        self.position_embedding = nn.Embedding(21, embedding_dim)
        
        # Causal transformer
        self.transformer = nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True
            ),
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim)
        )
        
        # Output heads
        self.pick_head = nn.Linear(embedding_dim, num_champions)
        self.value_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        champion_ids: torch.Tensor,
        action_ids: torch.Tensor,
        available_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with causal masking.
        
        Args:
            champion_ids: Draft sequence [batch, seq_len]
            action_ids: Action type for each position [batch, seq_len]
            available_mask: Mask of available champions [batch, num_champions]
            
        Returns:
            Dictionary with predictions
        """
        batch_size, seq_len = champion_ids.shape
        device = champion_ids.device
        
        # Build embeddings
        champ_emb = self.champion_embedding(champion_ids)
        action_emb = self.action_embedding(action_ids)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(pos_ids)
        
        x = champ_emb + action_emb + pos_emb
        
        # Causal mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=device
        )
        
        # Memory for decoder (use zeros, this is decoder-only style)
        memory = torch.zeros(batch_size, 1, self.embedding_dim, device=device)
        
        # Apply transformer
        hidden = self.transformer(x, memory, tgt_mask=causal_mask)
        
        # Predictions
        pick_logits = self.pick_head(hidden)  # [batch, seq, num_champs]
        
        # Mask unavailable champions if provided
        if available_mask is not None:
            # Expand mask to sequence length
            mask = available_mask.unsqueeze(1).expand(-1, seq_len, -1)
            pick_logits = pick_logits.masked_fill(~mask, float('-inf'))
        
        value = self.value_head(hidden).squeeze(-1)  # [batch, seq]
        
        return {
            'pick_logits': pick_logits,
            'value': value,
            'hidden_states': hidden
        }
    
    def sample_next(
        self,
        champion_ids: torch.Tensor,
        action_ids: torch.Tensor,
        available_mask: torch.Tensor,
        temperature: float = 1.0,
        top_k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample next champion pick.
        
        Args:
            champion_ids: Current draft sequence
            action_ids: Action types
            available_mask: Available champions
            temperature: Sampling temperature
            top_k: Optional top-k sampling
            
        Returns:
            Sampled champion ID and probability
        """
        with torch.no_grad():
            outputs = self.forward(champion_ids, action_ids, available_mask)
            logits = outputs['pick_logits'][:, -1]  # Last position
            
            # Apply temperature
            logits = logits / temperature
            
            # Top-k filtering
            if top_k is not None:
                top_values, top_indices = logits.topk(top_k, dim=-1)
                logits = torch.full_like(logits, float('-inf'))
                logits.scatter_(-1, top_indices, top_values)
            
            probs = F.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs, 1).squeeze(-1)
            sampled_probs = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            
            return sampled, sampled_probs
