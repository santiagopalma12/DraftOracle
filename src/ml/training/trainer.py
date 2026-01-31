"""
Model Training Pipeline.

Complete training infrastructure for all ML models.
"""
import os
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Any, Callable
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
import numpy as np

from src.ml.models.embeddings import (
    ChampionEmbedding,
    ChampionEmbeddingContrastive,
    ChampionEmbeddingWithContext
)
from src.ml.models.win_predictor import (
    WinProbabilityPredictor,
    DraftSequencePredictor
)
from src.ml.models.synergy_counter import (
    SynergyPredictionModel,
    CounterPredictionModel
)

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    # Model
    model_type: str = "win_predictor"
    num_champions: int = 170
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    dropout: float = 0.1
    
    # Training
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 100000
    gradient_clip: float = 1.0
    
    # Optimization
    use_amp: bool = True  # Automatic Mixed Precision
    accumulation_steps: int = 1
    
    # Checkpointing
    save_every: int = 5000
    eval_every: int = 1000
    checkpoint_dir: str = "checkpoints"
    
    # Logging
    log_every: int = 100
    wandb_project: Optional[str] = None
    experiment_name: str = "draftoracle"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class TrainingMetrics:
    """Training metrics tracker."""
    step: int = 0
    epoch: int = 0
    train_loss: float = 0.0
    train_accuracy: float = 0.0
    val_loss: float = 0.0
    val_accuracy: float = 0.0
    learning_rate: float = 0.0
    samples_per_second: float = 0.0
    gpu_memory_mb: float = 0.0
    
    history: List[Dict[str, float]] = field(default_factory=list)
    
    def update(self, **kwargs):
        """Update metrics."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        self.history.append({
            'step': self.step,
            **kwargs
        })
    
    def log(self):
        """Log current metrics."""
        logger.info(
            f"Step {self.step} | "
            f"Loss: {self.train_loss:.4f} | "
            f"Acc: {self.train_accuracy:.4f} | "
            f"LR: {self.learning_rate:.2e}"
        )


class WarmupCosineScheduler:
    """Learning rate scheduler with warmup and cosine decay."""
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        min_lr_factor: float = 0.1
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr_factor = min_lr_factor
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
        self.current_step = 0
    
    def step(self):
        """Update learning rate."""
        self.current_step += 1
        
        if self.current_step < self.warmup_steps:
            # Linear warmup
            factor = self.current_step / self.warmup_steps
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / (
                self.max_steps - self.warmup_steps
            )
            factor = self.min_lr_factor + 0.5 * (1 - self.min_lr_factor) * (
                1 + np.cos(np.pi * progress)
            )
        
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base_lr * factor
    
    def get_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']


class ModelTrainer:
    """
    Unified trainer for all DraftOracle models.
    
    Supports:
    - Mixed precision training
    - Gradient accumulation
    - Learning rate scheduling
    - Checkpointing
    - Metric logging
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        loss_fn: Optional[Callable] = None,
        device: Optional[torch.device] = None
    ):
        self.config = config
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Loss function
        self.loss_fn = loss_fn or nn.BCEWithLogitsLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Scheduler
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps
        )
        
        # Mixed precision
        self.scaler = GradScaler(enabled=config.use_amp)
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )
        
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=config.batch_size * 2,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
        else:
            self.val_loader = None
        
        # Metrics
        self.metrics = TrainingMetrics()
        
        # Checkpointing
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Best model tracking
        self.best_val_loss = float('inf')
    
    def train(self) -> TrainingMetrics:
        """
        Run full training loop.
        
        Returns:
            Final training metrics
        """
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        self.model.train()
        train_iter = iter(self.train_loader)
        
        running_loss = 0.0
        running_correct = 0
        running_samples = 0
        start_time = time.time()
        
        for step in range(1, self.config.max_steps + 1):
            self.metrics.step = step
            
            # Get batch
            try:
                batch = next(train_iter)
            except StopIteration:
                self.metrics.epoch += 1
                train_iter = iter(self.train_loader)
                batch = next(train_iter)
            
            # Move to device
            batch = self._to_device(batch)
            
            # Forward pass with AMP
            with autocast(enabled=self.config.use_amp):
                outputs = self.model(**self._get_model_inputs(batch))
                loss = self._compute_loss(outputs, batch)
                loss = loss / self.config.accumulation_steps
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Gradient accumulation
            if step % self.config.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()
            
            # Track metrics
            running_loss += loss.item() * self.config.accumulation_steps
            running_samples += batch['label'].size(0)
            
            # Compute accuracy if applicable
            if 'win_probability' in outputs:
                preds = outputs['win_probability'] > 0.5
                labels = batch['label'] > 0.5
                running_correct += (preds == labels).sum().item()
            
            # Logging
            if step % self.config.log_every == 0:
                elapsed = time.time() - start_time
                
                self.metrics.update(
                    train_loss=running_loss / self.config.log_every,
                    train_accuracy=running_correct / running_samples if running_samples > 0 else 0,
                    learning_rate=self.scheduler.get_lr(),
                    samples_per_second=running_samples / elapsed
                )
                self.metrics.log()
                
                running_loss = 0.0
                running_correct = 0
                running_samples = 0
                start_time = time.time()
            
            # Evaluation
            if step % self.config.eval_every == 0 and self.val_loader:
                val_loss, val_acc = self.evaluate()
                self.metrics.update(val_loss=val_loss, val_accuracy=val_acc)
                
                logger.info(f"Validation | Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best.pt')
                
                self.model.train()
            
            # Checkpointing
            if step % self.config.save_every == 0:
                self.save_checkpoint(f'step_{step}.pt')
        
        # Final save
        self.save_checkpoint('final.pt')
        
        return self.metrics
    
    def evaluate(self) -> tuple[float, float]:
        """
        Evaluate model on validation set.
        
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch = self._to_device(batch)
                
                with autocast(enabled=self.config.use_amp):
                    outputs = self.model(**self._get_model_inputs(batch))
                    loss = self._compute_loss(outputs, batch)
                
                total_loss += loss.item() * batch['label'].size(0)
                total_samples += batch['label'].size(0)
                
                if 'win_probability' in outputs:
                    preds = outputs['win_probability'] > 0.5
                    labels = batch['label'] > 0.5
                    total_correct += (preds == labels).sum().item()
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples if total_samples > 0 else 0
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.checkpoint_dir / filename
        
        checkpoint = {
            'step': self.metrics.step,
            'epoch': self.metrics.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_step': self.scheduler.current_step,
            'scaler_state_dict': self.scaler.state_dict(),
            'config': self.config.to_dict(),
            'metrics': {
                'train_loss': self.metrics.train_loss,
                'val_loss': self.metrics.val_loss,
                'best_val_loss': self.best_val_loss
            }
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.current_step = checkpoint['scheduler_step']
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.metrics.step = checkpoint['step']
        self.metrics.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['metrics']['best_val_loss']
        
        logger.info(f"Loaded checkpoint from {path} at step {self.metrics.step}")
    
    def _to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Move batch to device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
    
    def _get_model_inputs(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Extract model inputs from batch."""
        # Map batch keys to model argument names
        if hasattr(self.model, 'forward'):
            sig = self.model.forward.__code__.co_varnames
            return {k: v for k, v in batch.items() if k in sig and k != 'label'}
        return batch
    
    def _compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Compute loss from outputs and labels."""
        if hasattr(self.model, 'compute_loss'):
            return self.model.compute_loss(outputs, batch)['total_loss']
        
        # Default: BCE loss on win probability
        if 'win_probability' in outputs or 'win_logit' in outputs:
            logits = outputs.get('win_logit', outputs.get('win_probability'))
            return self.loss_fn(logits, batch['label'])
        
        return outputs.get('loss', torch.tensor(0.0, device=self.device))


def create_model(config: TrainingConfig) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        config: Training configuration
        
    Returns:
        Initialized model
    """
    if config.model_type == "embedding":
        return ChampionEmbedding(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout
        )
    
    elif config.model_type == "embedding_contrastive":
        base_model = ChampionEmbedding(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout
        )
        return ChampionEmbeddingContrastive(base_model)
    
    elif config.model_type == "embedding_context":
        return ChampionEmbeddingWithContext(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout
        )
    
    elif config.model_type == "win_predictor":
        return WinProbabilityPredictor(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            num_encoder_layers=config.num_layers,
            dropout=config.dropout
        )
    
    elif config.model_type == "draft_sequence":
        return DraftSequencePredictor(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout
        )
    
    elif config.model_type == "synergy":
        return SynergyPredictionModel(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout
        )
    
    elif config.model_type == "counter":
        return CounterPredictionModel(
            num_champions=config.num_champions,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout
        )
    
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")


def train_model(
    model_type: str,
    train_data_path: str,
    val_data_path: Optional[str] = None,
    checkpoint_dir: str = "checkpoints",
    **kwargs
) -> ModelTrainer:
    """
    Convenience function to train a model.
    
    Args:
        model_type: Type of model to train
        train_data_path: Path to training data
        val_data_path: Path to validation data
        checkpoint_dir: Directory for checkpoints
        **kwargs: Additional config overrides
        
    Returns:
        Trained ModelTrainer instance
    """
    # Load config
    config = TrainingConfig(
        model_type=model_type,
        checkpoint_dir=checkpoint_dir,
        **kwargs
    )
    
    # Create model
    model = create_model(config)
    
    # Load data (placeholder - would need actual dataset implementation)
    # train_dataset = DraftDataset(train_data_path)
    # val_dataset = DraftDataset(val_data_path) if val_data_path else None
    
    # Create trainer
    # trainer = ModelTrainer(model, config, train_dataset, val_dataset)
    
    # Train
    # trainer.train()
    
    logger.info("Training pipeline ready - needs dataset implementation")
    
    return None
