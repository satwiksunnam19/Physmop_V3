"""
Evaluation script for Hierarchical PhysMoP

Novel Evaluation Metrics:
1. Traditional: MPJPE, acceleration error
2. Physics consistency: momentum conservation, energy conservation, angular momentum
3. Hierarchical: global vs local error decomposition
4. Temporal: short/medium/long-term stability
"""

import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.HierarchicalPhysMoP import HierarchicalPhysMoP
from models.HierarchicalPhysics import GlobalPhysicsEncoder
import config
import constants


class HierarchicalEvaluator:
    """
    Comprehensive evaluator for hierarchical physics-informed models
    """
    def __init__(self, device='cuda'):
        self.device = device
        self.global_encoder = GlobalPhysicsEncoder().to(device)

    def compute_mpjpe(self, pred, gt, return_per_joint=False):
        """
        Mean Per Joint Position Error

        Args:
            pred: [B, T, D] predicted motion
            gt: [B, T, D] ground truth motion
            return_per_joint: whether to return per-joint error

        Returns:
            mpjpe: scalar (mm)
        """
        # Reshape to [B, T, num_joints, 3]
        pred_joints = pred.reshape(pred.shape[0], pred.shape[1], -1, 3)
        gt_joints = gt.reshape(gt.shape[0], gt.shape[1], -1, 3)

        # Compute euclidean distance
        error = torch.norm(pred_joints - gt_joints, dim=-1)  # [B, T, num_joints]

        if return_per_joint:
            return error.mean(dim=(0, 1))  # [num_joints]
        else:
            return error.mean().item() * 1000  # Convert to mm

    def compute_acceleration_error(self, pred, gt):
        """
        Acceleration error

        Args:
            pred: [B, T, D]
            gt: [B, T, D]

        Returns:
            accel_error: scalar (mm/s^2)
        """
        dt = constants.dt

        # Compute acceleration
        pred_accel = (pred[:, 2:] - 2*pred[:, 1:-1] + pred[:, :-2]) / (dt ** 2)
        gt_accel = (gt[:, 2:] - 2*gt[:, 1:-1] + gt[:, :-2]) / (dt ** 2)

        # Reshape to joints
        pred_accel_joints = pred_accel.reshape(pred_accel.shape[0], pred_accel.shape[1], -1, 3)
        gt_accel_joints = gt_accel.reshape(gt_accel.shape[0], gt_accel.shape[1], -1, 3)

        # Compute error
        error = torch.norm(pred_accel_joints - gt_accel_joints, dim=-1)
        return error.mean().item() * 1000  # Convert to mm/s^2

    def compute_momentum_conservation_error(self, motion):
        """
        Measure linear momentum conservation

        Args:
            motion: [B, T, D]

        Returns:
            momentum_error: scalar (momentum variation)
        """
        global_output = self.global_encoder(motion)
        linear_momentum = global_output['linear_momentum']  # [B, T, 3]

        # Compute momentum variation over time
        momentum_diff = linear_momentum[:, 1:] - linear_momentum[:, :-1]
        momentum_error = torch.norm(momentum_diff, dim=-1).mean().item()

        return momentum_error

    def compute_energy_conservation_error(self, motion):
        """
        Measure energy conservation

        Args:
            motion: [B, T, D]

        Returns:
            energy_error: scalar (energy variation)
        """
        global_output = self.global_encoder(motion)
        energy = global_output['energy']  # [B, T, 1]

        # Compute energy variation over time
        energy_diff = energy[:, 1:] - energy[:, :-1]
        energy_error = torch.abs(energy_diff).mean().item()

        return energy_error

    def compute_angular_momentum_conservation_error(self, motion):
        """
        Measure angular momentum conservation

        Args:
            motion: [B, T, D]

        Returns:
            angular_error: scalar
        """
        global_output = self.global_encoder(motion)
        angular_momentum = global_output['angular_momentum']  # [B, T, 3]

        # Compute angular momentum variation
        angular_diff = angular_momentum[:, 1:] - angular_momentum[:, :-1]
        angular_error = torch.norm(angular_diff, dim=-1).mean().item()

        return angular_error

    def compute_temporal_consistency(self, pred, gt, horizons=[80, 160, 320, 400, 560, 720, 880, 1000]):
        """
        Compute MPJPE at different time horizons

        Args:
            pred: [B, T, D]
            gt: [B, T, D]
            horizons: list of time horizons in ms

        Returns:
            temporal_errors: dict {horizon: error}
        """
        dt_ms = constants.dt * 1000  # Convert to ms
        temporal_errors = {}

        for horizon_ms in horizons:
            frame_idx = int(horizon_ms / dt_ms)
            if frame_idx < pred.shape[1]:
                pred_at_t = pred[:, frame_idx]
                gt_at_t = gt[:, frame_idx]

                # Compute error
                pred_joints = pred_at_t.reshape(pred_at_t.shape[0], -1, 3)
                gt_joints = gt_at_t.reshape(gt_at_t.shape[0], -1, 3)
                error = torch.norm(pred_joints - gt_joints, dim=-1).mean().item() * 1000

                temporal_errors[horizon_ms] = error

        return temporal_errors

    def compute_hierarchical_error_decomposition(self, pred, gt):
        """
        Decompose error into global and local components

        Args:
            pred: [B, T, D]
            gt: [B, T, D]

        Returns:
            error_dict: dict with global and local errors
        """
        # Global error (CoM trajectory)
        global_output_pred = self.global_encoder(pred)
        global_output_gt = self.global_encoder(gt)

        com_pred = global_output_pred['com']  # [B, T, 3]
        com_gt = global_output_gt['com']

        global_error = torch.norm(com_pred - com_gt, dim=-1).mean().item() * 1000

        # Local error (relative to CoM)
        # Subtract root position to get relative motion
        pred_relative = pred.clone()
        gt_relative = gt.clone()

        pred_relative[:, :, :3] = 0  # Zero out root
        gt_relative[:, :, :3] = 0

        local_error = self.compute_mpjpe(pred_relative, gt_relative)

        return {
            'global_error_mm': global_error,
            'local_error_mm': local_error
        }

    def evaluate_model(self, model, dataloader):
        """
        Comprehensive model evaluation

        Args:
            model: HierarchicalPhysMoP model
            dataloader: test data loader

        Returns:
            metrics: dict with all evaluation metrics
        """
        model.eval()

        metrics = {
            'mpjpe': [],
            'acceleration_error': [],
            'momentum_conservation': [],
            'energy_conservation': [],
            'angular_momentum_conservation': [],
            'temporal_errors': {h: [] for h in [80, 160, 320, 400, 560, 720, 880, 1000]},
            'global_error': [],
            'local_error': []
        }

        print("Evaluating model...")
        with torch.no_grad():
            for batch in tqdm(dataloader):
                motion_input = batch['motion_input'].to(self.device)
                motion_gt = batch['motion_gt'].to(self.device)

                # Get predictions
                predictions, _ = model(motion_input, mode='test')
                motion_pred = predictions['final_fused']

                # Ensure same length
                min_len = min(motion_pred.shape[1], motion_gt.shape[1])
                motion_pred = motion_pred[:, :min_len]
                motion_gt = motion_gt[:, :min_len]

                # Compute metrics
                mpjpe = self.compute_mpjpe(motion_pred, motion_gt)
                metrics['mpjpe'].append(mpjpe)

                accel_error = self.compute_acceleration_error(motion_pred, motion_gt)
                metrics['acceleration_error'].append(accel_error)

                # Physics consistency metrics
                momentum_error = self.compute_momentum_conservation_error(motion_pred)
                metrics['momentum_conservation'].append(momentum_error)

                energy_error = self.compute_energy_conservation_error(motion_pred)
                metrics['energy_conservation'].append(energy_error)

                angular_error = self.compute_angular_momentum_conservation_error(motion_pred)
                metrics['angular_momentum_conservation'].append(angular_error)

                # Temporal consistency
                temporal_errors = self.compute_temporal_consistency(motion_pred, motion_gt)
                for horizon, error in temporal_errors.items():
                    metrics['temporal_errors'][horizon].append(error)

                # Hierarchical error decomposition
                hierarchical_errors = self.compute_hierarchical_error_decomposition(motion_pred, motion_gt)
                metrics['global_error'].append(hierarchical_errors['global_error_mm'])
                metrics['local_error'].append(hierarchical_errors['local_error_mm'])

        # Average all metrics
        results = {
            'MPJPE (mm)': np.mean(metrics['mpjpe']),
            'Acceleration Error (mm/s^2)': np.mean(metrics['acceleration_error']),
            'Momentum Conservation Error': np.mean(metrics['momentum_conservation']),
            'Energy Conservation Error': np.mean(metrics['energy_conservation']),
            'Angular Momentum Error': np.mean(metrics['angular_momentum_conservation']),
            'Global Error (mm)': np.mean(metrics['global_error']),
            'Local Error (mm)': np.mean(metrics['local_error'])
        }

        # Temporal errors
        for horizon in metrics['temporal_errors'].keys():
            if len(metrics['temporal_errors'][horizon]) > 0:
                results[f'MPJPE @ {horizon}ms (mm)'] = np.mean(metrics['temporal_errors'][horizon])

        return results

    def plot_temporal_profile(self, temporal_errors, save_path=None):
        """
        Plot MPJPE over time

        Args:
            temporal_errors: dict {horizon: error}
            save_path: path to save figure
        """
        horizons = sorted(temporal_errors.keys())
        errors = [temporal_errors[h] for h in horizons]

        plt.figure(figsize=(10, 6))
        plt.plot(horizons, errors, marker='o', linewidth=2, markersize=8)
        plt.xlabel('Time Horizon (ms)', fontsize=14)
        plt.ylabel('MPJPE (mm)', fontsize=14)
        plt.title('Temporal Error Profile', fontsize=16)
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Temporal profile saved: {save_path}')
        else:
            plt.show()

        plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Hierarchical PhysMoP')

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='AMASS',
                       help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='./dataset/data_processed',
                       help='Data directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--save_dir', type=str, default='./results/hierarchical',
                       help='Directory to save results')

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load model
    print(f'\nLoading model from {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = HierarchicalPhysMoP(
        hist_length=config.hist_length,
        use_physmop=True,
        use_hierarchical=True,
        use_adaptive_fusion=True
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    print(f'Model loaded (epoch {checkpoint["epoch"]}, loss {checkpoint["loss"]:.4f})')

    # Load test data
    from train_hierarchical import get_dataloader
    test_loader = get_dataloader(args, split='test')

    # Evaluator
    evaluator = HierarchicalEvaluator(device=device)

    # Evaluate
    print('\n' + '='*60)
    print('Starting Evaluation')
    print('='*60 + '\n')

    results = evaluator.evaluate_model(model, test_loader)

    # Print results
    print('\n' + '='*60)
    print('Evaluation Results')
    print('='*60 + '\n')

    for metric, value in results.items():
        print(f'{metric:40s}: {value:8.2f}')

    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    results_path = os.path.join(args.save_dir, 'evaluation_results.txt')

    with open(results_path, 'w') as f:
        f.write('Hierarchical PhysMoP Evaluation Results\n')
        f.write('='*60 + '\n\n')
        for metric, value in results.items():
            f.write(f'{metric:40s}: {value:8.2f}\n')

    print(f'\nResults saved: {results_path}')

    # Plot temporal profile
    temporal_errors = {k.split('@')[1].strip().split('ms')[0]: v
                      for k, v in results.items() if 'MPJPE @' in k}
    temporal_errors = {int(k): v for k, v in temporal_errors.items()}

    if temporal_errors:
        plot_path = os.path.join(args.save_dir, 'temporal_profile.png')
        evaluator.plot_temporal_profile(temporal_errors, save_path=plot_path)

    print('\n' + '='*60)
    print('Evaluation Complete')
    print('='*60 + '\n')


if __name__ == '__main__':
    main()
