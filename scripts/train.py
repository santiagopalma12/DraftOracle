"""
Training Script for DraftOracle Models.

Usage:
    python -m scripts.train --model win_predictor --data data/matches.jsonl

Arguments:
    --model: Model type (embedding, win_predictor, synergy, counter, draft_sequence)
    --data: Path to training data
    --val-data: Optional path to validation data
    --checkpoint-dir: Directory for saving checkpoints
    --batch-size: Training batch size
    --lr: Learning rate
    --epochs: Number of training epochs
    --gpu: GPU index to use (-1 for CPU)
"""
import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml.training.trainer import (
    TrainingConfig,
    ModelTrainer,
    create_model
)
from src.ml.data.datasets import (
    DraftDataset,
    SynergyPairDataset,
    CounterMatchupDataset,
    DraftSequenceDataset
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train DraftOracle ML models',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model configuration
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='win_predictor',
        choices=['embedding', 'embedding_contrastive', 'embedding_context',
                 'win_predictor', 'draft_sequence', 'synergy', 'counter'],
        help='Model type to train'
    )
    parser.add_argument(
        '--num-champions',
        type=int,
        default=170,
        help='Total number of champions'
    )
    parser.add_argument(
        '--embedding-dim',
        type=int,
        default=128,
        help='Embedding dimension'
    )
    parser.add_argument(
        '--hidden-dim',
        type=int,
        default=256,
        help='Hidden layer dimension'
    )
    parser.add_argument(
        '--num-heads',
        type=int,
        default=8,
        help='Number of attention heads'
    )
    parser.add_argument(
        '--num-layers',
        type=int,
        default=4,
        help='Number of transformer layers'
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.1,
        help='Dropout rate'
    )
    
    # Data
    parser.add_argument(
        '--data', '-d',
        type=str,
        required=True,
        help='Path to training data'
    )
    parser.add_argument(
        '--val-data',
        type=str,
        default=None,
        help='Path to validation data'
    )
    parser.add_argument(
        '--champion-map',
        type=str,
        default=None,
        help='Path to champion name->ID mapping JSON'
    )
    
    # Training
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=64,
        help='Training batch size'
    )
    parser.add_argument(
        '--lr', '--learning-rate',
        type=float,
        default=1e-4,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.01,
        help='Weight decay'
    )
    parser.add_argument(
        '--warmup-steps',
        type=int,
        default=1000,
        help='Warmup steps for scheduler'
    )
    parser.add_argument(
        '--max-steps',
        type=int,
        default=100000,
        help='Maximum training steps'
    )
    parser.add_argument(
        '--gradient-clip',
        type=float,
        default=1.0,
        help='Gradient clipping norm'
    )
    
    # Optimization
    parser.add_argument(
        '--no-amp',
        action='store_true',
        help='Disable automatic mixed precision'
    )
    parser.add_argument(
        '--accumulation-steps',
        type=int,
        default=1,
        help='Gradient accumulation steps'
    )
    
    # Checkpointing
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoints',
        help='Directory for checkpoints'
    )
    parser.add_argument(
        '--save-every',
        type=int,
        default=5000,
        help='Save checkpoint every N steps'
    )
    parser.add_argument(
        '--eval-every',
        type=int,
        default=1000,
        help='Evaluate every N steps'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    # Logging
    parser.add_argument(
        '--log-every',
        type=int,
        default=100,
        help='Log every N steps'
    )
    parser.add_argument(
        '--wandb-project',
        type=str,
        default=None,
        help='Weights & Biases project name'
    )
    parser.add_argument(
        '--experiment-name',
        type=str,
        default='draftoracle',
        help='Experiment name'
    )
    
    # Hardware
    parser.add_argument(
        '--gpu',
        type=int,
        default=0,
        help='GPU index (-1 for CPU)'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Data loader workers'
    )
    
    return parser.parse_args()


def get_dataset(args: argparse.Namespace, is_train: bool = True):
    """Create appropriate dataset based on model type."""
    data_path = args.data if is_train else args.val_data
    
    if data_path is None:
        return None
    
    champion_map = {}
    if args.champion_map:
        import json
        with open(args.champion_map) as f:
            champion_map = json.load(f)
    
    if args.model in ['embedding', 'embedding_contrastive', 'synergy']:
        return SynergyPairDataset(data_path)
    
    elif args.model == 'counter':
        return CounterMatchupDataset(data_path)
    
    elif args.model == 'draft_sequence':
        return DraftSequenceDataset(data_path)
    
    else:  # win_predictor, embedding_context
        return DraftDataset(
            data_path,
            champion_to_id=champion_map,
            augment=is_train
        )


def main():
    """Main training entry point."""
    args = parse_args()
    
    # Set device
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        logger.info(f"Using GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")
    
    # Create config
    config = TrainingConfig(
        model_type=args.model,
        num_champions=args.num_champions,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        gradient_clip=args.gradient_clip,
        use_amp=not args.no_amp,
        accumulation_steps=args.accumulation_steps,
        save_every=args.save_every,
        eval_every=args.eval_every,
        checkpoint_dir=args.checkpoint_dir,
        log_every=args.log_every,
        wandb_project=args.wandb_project,
        experiment_name=args.experiment_name
    )
    
    logger.info(f"Training configuration:\n{config.to_dict()}")
    
    # Create model
    model = create_model(config)
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {args.model} with {num_params:,} parameters")
    
    # Create datasets
    train_dataset = get_dataset(args, is_train=True)
    val_dataset = get_dataset(args, is_train=False)
    
    if train_dataset is None:
        logger.error("Training data is required")
        sys.exit(1)
    
    logger.info(f"Training samples: {len(train_dataset)}")
    if val_dataset:
        logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device=device
    )
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    logger.info("Starting training...")
    metrics = trainer.train()
    
    logger.info(f"Training complete! Final metrics:")
    logger.info(f"  Train Loss: {metrics.train_loss:.4f}")
    logger.info(f"  Train Acc:  {metrics.train_accuracy:.4f}")
    if val_dataset:
        logger.info(f"  Val Loss:   {metrics.val_loss:.4f}")
        logger.info(f"  Val Acc:    {metrics.val_accuracy:.4f}")


if __name__ == '__main__':
    main()
