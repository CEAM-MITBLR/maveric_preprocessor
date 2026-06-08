"""
Training Script for NVIDIA Thor GPU
Configured for: CUDA 13.0, Driver 580.00, NVIDIA Thor GPU
Date: 2026-04-28

This script trains the OneRestore model on a remote GPU system.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
from pathlib import Path
import argparse
import logging
from datetime import datetime

# Import GPU configuration
from gpu_config import set_cuda_env, verify_gpu, get_device, TRAINING_CONFIG, GPU_CONFIG

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training_log.txt'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class TrainingPipeline:
    """Main training pipeline for OneRestore on NVIDIA Thor"""
    
    def __init__(self, config_dict=None):
        self.device = get_device()
        self.config = config_dict or TRAINING_CONFIG
        self.gpu_config = GPU_CONFIG
        
        logger.info(f"Initialized Training Pipeline on {self.device}")
        logger.info(f"GPU: {self.gpu_config['gpu_name']}")
        logger.info(f"CUDA Version: {self.gpu_config['cuda_version']}")
        
    def load_model(self, model_path=None):
        """Load the OneRestore model"""
        try:
            # Import model - adjust path as needed
            from model.OneRestore import OneRestore
            
            logger.info("Loading OneRestore model...")
            self.model = OneRestore()
            self.model = self.model.to(self.device)
            
            if model_path and os.path.exists(model_path):
                logger.info(f"Loading checkpoint from {model_path}")
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
            
            logger.info("Model loaded successfully")
            return self.model
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def setup_optimizer(self):
        """Setup optimizer with mixed precision support"""
        try:
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
            logger.info("Optimizer initialized: AdamW")
            return optimizer
        except Exception as e:
            logger.error(f"Error setting up optimizer: {e}")
            raise
    
    def setup_loss(self):
        """Setup loss function"""
        try:
            from model.loss import RestoreLoss
            loss_fn = RestoreLoss().to(self.device)
            logger.info("Loss function initialized")
            return loss_fn
        except Exception as e:
            logger.warning(f"Could not import custom loss, using L1Loss: {e}")
            return nn.L1Loss().to(self.device)
    
    def create_data_loaders(self, data_path, batch_size=None):
        """Create data loaders for training"""
        batch_size = batch_size or self.config['batch_size_single_gpu']
        num_workers = self.config['num_workers']
        
        try:
            from utils.utils_data import get_dataloaders
            train_loader, val_loader = get_dataloaders(
                data_path,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=self.config['pin_memory']
            )
            logger.info(f"Data loaders created with batch_size={batch_size}")
            return train_loader, val_loader
        except Exception as e:
            logger.error(f"Error creating data loaders: {e}")
            raise
    
    def train_epoch(self, train_loader, optimizer, loss_fn, epoch, max_epochs):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        logger.info(f"Epoch {epoch+1}/{max_epochs} - Starting training...")
        
        for batch_idx, (input_img, target_img) in enumerate(train_loader):
            input_img = input_img.to(self.device)
            target_img = target_img.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            output = self.model(input_img)
            loss = loss_fn(output, target_img)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                logger.info(
                    f"Epoch {epoch+1} [{batch_idx+1}/{len(train_loader)}] "
                    f"Loss: {avg_loss:.6f}"
                )
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader, loss_fn):
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for input_img, target_img in val_loader:
                input_img = input_img.to(self.device)
                target_img = target_img.to(self.device)
                
                output = self.model(input_img)
                loss = loss_fn(output, target_img)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        logger.info(f"Validation Loss: {avg_loss:.6f}")
        return avg_loss
    
    def save_checkpoint(self, epoch, optimizer, loss, checkpoint_dir='ckpts'):
        """Save training checkpoint"""
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"checkpoint_epoch_{epoch:04d}.pt"
        )
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'gpu_config': self.gpu_config,
            'training_config': self.config,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        return checkpoint_path
    
    def train(self, data_path, num_epochs=100, checkpoint_dir='ckpts', 
              resume_from=None):
        """Main training loop"""
        logger.info("=" * 60)
        logger.info("STARTING TRAINING")
        logger.info("=" * 60)
        
        # Setup
        self.load_model(resume_from)
        optimizer = self.setup_optimizer()
        loss_fn = self.setup_loss()
        train_loader, val_loader = self.create_data_loaders(data_path)
        
        best_val_loss = float('inf')
        
        # Training loop
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(
                train_loader, optimizer, loss_fn, epoch, num_epochs
            )
            val_loss = self.validate(val_loader, loss_fn)
            
            # Save checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, optimizer, val_loss, checkpoint_dir)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, optimizer, val_loss, checkpoint_dir)
                logger.info(f"Best model saved with val_loss: {best_val_loss:.6f}")
        
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED")
        logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Train OneRestore on NVIDIA Thor GPU'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/',
        help='Path to training data'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size (uses config default if not specified)'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='ckpts',
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--resume-from',
        type=str,
        default=None,
        help='Resume training from checkpoint'
    )
    
    args = parser.parse_args()
    
    # Initialize GPU
    set_cuda_env()
    if not verify_gpu():
        logger.error("GPU verification failed!")
        sys.exit(1)
    
    # Start training
    try:
        config = TRAINING_CONFIG.copy()
        if args.batch_size:
            config['batch_size_single_gpu'] = args.batch_size
        
        pipeline = TrainingPipeline(config)
        pipeline.train(
            data_path=args.data_path,
            num_epochs=args.epochs,
            checkpoint_dir=args.checkpoint_dir,
            resume_from=args.resume_from
        )
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
