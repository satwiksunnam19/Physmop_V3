"""
Training script for Hierarchical PhysMoP

Multi-stage training strategy:
    Stage 1: Train PhysMoP baseline (if not already trained)
    Stage 2: Train hierarchical model
    Stage 3: Train adaptive fusion (freeze PhysMoP and hierarchical)
    Stage 4: Fine-tune end-to-end
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from models.HierarchicalPhysMoP import HierarchicalPhysMoP
import config
import constants


def parse_args():
    parser = argparse.ArgumentParser(description='Train Hierarchical PhysMoP')

    # Model configuration
    parser.add_argument('--use_physmop', type=bool, default=True,
                       help='Use PhysMoP branch')
    parser.add_argument('--use_hierarchical', type=bool, default=True,
                       help='Use hierarchical latent dynamics')
    parser.add_argument('--use_adaptive_fusion', type=bool, default=True,
                       help='Use adaptive fusion')

    # Training configuration
    parser.add_argument('--stage', type=int, default=1,
                       help='Training stage (1: PhysMoP, 2: Hierarchical, 3: Fusion, 4: End-to-end)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')

    # Checkpoint
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint')
    parser.add_argument('--physmop_checkpoint', type=str, default=None,
                       help='Path to pretrained PhysMoP checkpoint')
    parser.add_argument('--save_dir', type=str, default='./logs/hierarchical',
                       help='Directory to save checkpoints')

    # Dataset
    parser.add_argument('--dataset', type=str, default='AMASS',
                       help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='./dataset/data_processed',
                       help='Data directory')

    # Logging
    parser.add_argument('--log_interval', type=int, default=10,
                       help='Log interval (batches)')
    parser.add_argument('--save_interval', type=int, default=5,
                       help='Save interval (epochs)')

    args = parser.parse_args()
    return args


def get_dataloader(args, split='train'):
    """
    Load dataset
    Note: This is a placeholder. Replace with actual AMASS data loader
    """
    # TODO: Implement proper AMASS data loading
    # For now, create dummy data
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples=1000):
            self.num_samples = num_samples
            self.hist_length = config.hist_length
            self.total_length = config.total_length

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            motion = torch.randn(self.total_length, 63)
            return {
                'motion': motion,
                'motion_input': motion[:self.hist_length],
                'motion_gt': motion
            }

    dataset = DummyDataset(num_samples=1000 if split == 'train' else 200)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(split == 'train'),
        num_workers=4,
        pin_memory=True
    )

    return dataloader


def train_stage_1(model, dataloader, optimizer, device, epoch, args):
    """
    Stage 1: Train PhysMoP baseline
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f'Stage 1 - Epoch {epoch}')

    for batch_idx, batch in enumerate(pbar):
        motion_input = batch['motion_input'].to(device)
        motion_gt = batch['motion_gt'].to(device)

        optimizer.zero_grad()

        # Forward pass (PhysMoP only)
        predictions, losses = model(motion_input, motion_gt, mode='train')

        # Use only PhysMoP losses
        loss = losses.get('loss_keypoint_data', 0) + losses.get('loss_keypoint_physics', 0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % args.log_interval == 0:
            pbar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / num_batches
    print(f'Stage 1 - Epoch {epoch}: Average Loss = {avg_loss:.4f}')

    return avg_loss


def train_stage_2(model, dataloader, optimizer, device, epoch, args):
    """
    Stage 2: Train hierarchical model (freeze PhysMoP)
    """
    model.train()
    model.freeze_physmop()  # Freeze PhysMoP

    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f'Stage 2 - Epoch {epoch}')

    for batch_idx, batch in enumerate(pbar):
        motion_input = batch['motion_input'].to(device)
        motion_gt = batch['motion_gt'].to(device)

        optimizer.zero_grad()

        predictions, losses = model(motion_input, motion_gt, mode='train')

        # Use hierarchical losses
        loss = losses.get('total_loss', 0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % args.log_interval == 0:
            loss_str = f"loss: {loss.item():.4f}"
            if 'loss_global_physics' in losses:
                loss_str += f", global: {losses['loss_global_physics'].item():.4f}"
            if 'loss_limb_physics' in losses:
                loss_str += f", limb: {losses['loss_limb_physics'].item():.4f}"
            pbar.set_postfix_str(loss_str)

    avg_loss = total_loss / num_batches
    print(f'Stage 2 - Epoch {epoch}: Average Loss = {avg_loss:.4f}')

    return avg_loss


def train_stage_3(model, dataloader, optimizer, device, epoch, args):
    """
    Stage 3: Train adaptive fusion (freeze PhysMoP and hierarchical)
    """
    model.train()
    model.freeze_physmop()
    model.freeze_hierarchical()

    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f'Stage 3 - Epoch {epoch}')

    for batch_idx, batch in enumerate(pbar):
        motion_input = batch['motion_input'].to(device)
        motion_gt = batch['motion_gt'].to(device)

        optimizer.zero_grad()

        predictions, losses = model(motion_input, motion_gt, mode='train')

        # Use final fusion loss
        loss = losses.get('loss_final', 0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % args.log_interval == 0:
            pbar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / num_batches
    print(f'Stage 3 - Epoch {epoch}: Average Loss = {avg_loss:.4f}')

    return avg_loss


def train_stage_4(model, dataloader, optimizer, device, epoch, args):
    """
    Stage 4: Fine-tune end-to-end
    """
    model.train()
    model.unfreeze_all()  # Unfreeze all parameters

    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f'Stage 4 - Epoch {epoch}')

    for batch_idx, batch in enumerate(pbar):
        motion_input = batch['motion_input'].to(device)
        motion_gt = batch['motion_gt'].to(device)

        optimizer.zero_grad()

        predictions, losses = model(motion_input, motion_gt, mode='train')

        # Use total loss
        loss = losses.get('total_loss', 0)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % args.log_interval == 0:
            pbar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / num_batches
    print(f'Stage 4 - Epoch {epoch}: Average Loss = {avg_loss:.4f}')

    return avg_loss


def save_checkpoint(model, optimizer, epoch, loss, args, filename):
    """Save checkpoint"""
    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'args': vars(args)
    }
    path = os.path.join(args.save_dir, filename)
    torch.save(checkpoint, path)
    print(f'Checkpoint saved: {path}')


def load_checkpoint(model, optimizer, checkpoint_path):
    """Load checkpoint"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f'Checkpoint loaded: {checkpoint_path} (epoch {epoch}, loss {loss:.4f})')
    return epoch, loss


def main():
    args = parse_args()

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Model
    model = HierarchicalPhysMoP(
        hist_length=config.hist_length,
        use_physmop=args.use_physmop,
        use_hierarchical=args.use_hierarchical,
        use_adaptive_fusion=args.use_adaptive_fusion
    ).to(device)

    print(f'\nModel Configuration:')
    print(f'  PhysMoP: {args.use_physmop}')
    print(f'  Hierarchical: {args.use_hierarchical}')
    print(f'  Adaptive Fusion: {args.use_adaptive_fusion}')
    print(f'  Training Stage: {args.stage}')

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nTotal parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')

    # Optimizer
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Load checkpoint if specified
    start_epoch = 1
    if args.checkpoint is not None:
        start_epoch, _ = load_checkpoint(model, optimizer, args.checkpoint)
        start_epoch += 1

    # Load pretrained PhysMoP if specified
    if args.physmop_checkpoint is not None and args.use_physmop:
        print(f'\nLoading pretrained PhysMoP from {args.physmop_checkpoint}')
        # TODO: Implement loading pretrained PhysMoP weights

    # Data loaders
    train_loader = get_dataloader(args, split='train')
    val_loader = get_dataloader(args, split='val')

    print(f'\nDataset: {args.dataset}')
    print(f'Train batches: {len(train_loader)}')
    print(f'Val batches: {len(val_loader)}')

    # Training function based on stage
    train_fn = {
        1: train_stage_1,
        2: train_stage_2,
        3: train_stage_3,
        4: train_stage_4
    }[args.stage]

    # Training loop
    print(f'\n{"="*60}')
    print(f'Starting Training - Stage {args.stage}')
    print(f'{"="*60}\n')

    best_loss = float('inf')

    for epoch in range(start_epoch, start_epoch + args.num_epochs):
        # Train
        train_loss = train_fn(model, train_loader, optimizer, device, epoch, args)

        # Validation
        # TODO: Implement validation

        # Save checkpoint
        if epoch % args.save_interval == 0:
            filename = f'stage{args.stage}_epoch{epoch}.pt'
            save_checkpoint(model, optimizer, epoch, train_loss, args, filename)

        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            filename = f'stage{args.stage}_best.pt'
            save_checkpoint(model, optimizer, epoch, train_loss, args, filename)
            print(f'Best model saved (loss: {best_loss:.4f})')

    print(f'\n{"="*60}')
    print(f'Training Complete - Stage {args.stage}')
    print(f'Best Loss: {best_loss:.4f}')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()
