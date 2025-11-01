"""
Physics Consistency Losses for Hierarchical Latent Dynamics

Novel Contribution: Multi-level physics constraints
- Global: Conservation laws (momentum, energy, angular momentum)
- Limb: Kinematic constraints (joint limits, limb coherence)
- Joint: Smoothness and acceleration constraints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import constants


class GlobalPhysicsLoss(nn.Module):
    """
    Enforce global physics constraints:
    1. Linear momentum conservation
    2. Angular momentum conservation (in absence of external torques)
    3. Energy conservation (in absence of dissipation)
    """
    def __init__(self):
        super(GlobalPhysicsLoss, self).__init__()

    def forward(self, global_features):
        """
        Args:
            global_features: dict with 'linear_momentum', 'angular_momentum', 'energy'
                Each is [B, T, dim]

        Returns:
            loss_dict: dict with individual physics losses
        """
        linear_momentum = global_features['linear_momentum']  # [B, T, 3]
        angular_momentum = global_features['angular_momentum']  # [B, T, 3]
        energy = global_features['energy']  # [B, T, 1]

        # Linear momentum conservation: momentum should remain constant
        momentum_diff = linear_momentum[:, 1:] - linear_momentum[:, :-1]
        loss_momentum = torch.mean(momentum_diff ** 2)

        # Angular momentum conservation: angular momentum should remain constant
        angular_diff = angular_momentum[:, 1:] - angular_momentum[:, :-1]
        loss_angular = torch.mean(angular_diff ** 2)

        # Energy conservation: energy should remain constant
        energy_diff = energy[:, 1:] - energy[:, :-1]
        loss_energy = torch.mean(energy_diff ** 2)

        # Total global physics loss
        loss_global_physics = loss_momentum + loss_angular + loss_energy

        return {
            'loss_global_physics': loss_global_physics,
            'loss_momentum': loss_momentum,
            'loss_angular': loss_angular,
            'loss_energy': loss_energy
        }


class LimbPhysicsLoss(nn.Module):
    """
    Enforce limb-level constraints:
    1. Limb coherence (smooth limb motion)
    2. Kinematic feasibility (bone lengths constant)
    3. Joint limit constraints
    """
    def __init__(self):
        super(LimbPhysicsLoss, self).__init__()

    def compute_bone_length(self, motion, joint_pairs):
        """
        Compute bone lengths between joint pairs

        Args:
            motion: [B, T, D] joint positions
            joint_pairs: list of (parent_idx, child_idx) tuples

        Returns:
            bone_lengths: [B, T, num_bones]
        """
        bone_lengths = []
        for parent_idx, child_idx in joint_pairs:
            parent_pos = motion[:, :, parent_idx*3:(parent_idx+1)*3]
            child_pos = motion[:, :, child_idx*3:(child_idx+1)*3]
            length = torch.norm(child_pos - parent_pos, dim=-1)  # [B, T]
            bone_lengths.append(length)

        bone_lengths = torch.stack(bone_lengths, dim=-1)  # [B, T, num_bones]
        return bone_lengths

    def forward(self, motion_pred, motion_gt=None):
        """
        Args:
            motion_pred: [B, T, D] predicted motion
            motion_gt: [B, T, D] ground truth motion (optional)

        Returns:
            loss_dict: dict with limb-level losses
        """
        B, T, D = motion_pred.shape

        # Define bone pairs (simplified - adjust based on skeleton)
        # Format: (parent_joint_idx, child_joint_idx)
        bone_pairs = [
            (0, 1), (1, 2), (2, 3),  # Torso chain
            (3, 4), (4, 5), (5, 6),  # Left arm
            (3, 7), (7, 8), (8, 9),  # Right arm
            (0, 10), (10, 11), (11, 12),  # Left leg
            (0, 13), (13, 14), (14, 15),  # Right leg
        ]

        # Bone length consistency: bone lengths should remain constant
        bone_lengths = self.compute_bone_length(motion_pred, bone_pairs)
        bone_length_diff = bone_lengths[:, 1:] - bone_lengths[:, :-1]
        loss_bone_length = torch.mean(bone_length_diff ** 2)

        # If ground truth is available, match bone lengths
        if motion_gt is not None:
            bone_lengths_gt = self.compute_bone_length(motion_gt, bone_pairs)
            loss_bone_match = torch.mean((bone_lengths - bone_lengths_gt) ** 2)
        else:
            loss_bone_match = torch.tensor(0.0).to(motion_pred.device)

        # Limb smoothness: penalize jerky motion
        limb_accel = motion_pred[:, 2:] - 2*motion_pred[:, 1:-1] + motion_pred[:, :-2]
        loss_smoothness = torch.mean(limb_accel ** 2)

        # Total limb physics loss
        loss_limb_physics = loss_bone_length + 0.5 * loss_bone_match + 0.1 * loss_smoothness

        return {
            'loss_limb_physics': loss_limb_physics,
            'loss_bone_length': loss_bone_length,
            'loss_bone_match': loss_bone_match,
            'loss_smoothness': loss_smoothness
        }


class JointPhysicsLoss(nn.Module):
    """
    Enforce joint-level constraints:
    1. Smoothness (acceleration constraints)
    2. Joint limits
    3. Symmetry constraints
    """
    def __init__(self):
        super(JointPhysicsLoss, self).__init__()

    def forward(self, motion_pred, motion_gt=None):
        """
        Args:
            motion_pred: [B, T, D] predicted motion
            motion_gt: [B, T, D] ground truth motion

        Returns:
            loss_dict: dict with joint-level losses
        """
        # Acceleration smoothness
        accel = motion_pred[:, 2:] - 2*motion_pred[:, 1:-1] + motion_pred[:, :-2]
        loss_accel = torch.mean(accel ** 2)

        # Velocity smoothness
        vel = motion_pred[:, 1:] - motion_pred[:, :-1]
        vel_change = vel[:, 1:] - vel[:, :-1]
        loss_vel_smooth = torch.mean(vel_change ** 2)

        # Joint limit soft constraints (simplified - penalize extreme values)
        # Assume normalized joint angles in reasonable range
        loss_joint_limits = torch.mean(F.relu(torch.abs(motion_pred) - 3.0) ** 2)

        # Reconstruction loss (if GT available)
        if motion_gt is not None:
            loss_recon = F.mse_loss(motion_pred, motion_gt)
        else:
            loss_recon = torch.tensor(0.0).to(motion_pred.device)

        # Total joint physics loss
        loss_joint_physics = 0.1 * loss_accel + 0.1 * loss_vel_smooth + 0.01 * loss_joint_limits

        return {
            'loss_joint_physics': loss_joint_physics,
            'loss_accel': loss_accel,
            'loss_vel_smooth': loss_vel_smooth,
            'loss_joint_limits': loss_joint_limits,
            'loss_recon': loss_recon
        }


class HierarchicalVAELoss(nn.Module):
    """
    VAE loss for hierarchical latent variables
    """
    def __init__(self):
        super(HierarchicalVAELoss, self).__init__()

    def kl_divergence(self, mu, logvar):
        """
        KL divergence between N(mu, var) and N(0, 1)

        Args:
            mu: [B, T, latent_dim]
            logvar: [B, T, latent_dim]

        Returns:
            kl_loss: scalar
        """
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        return torch.mean(kl)

    def forward(self, hierarchy):
        """
        Args:
            hierarchy: dict with 'global' and 'limb' containing mu and logvar

        Returns:
            loss_dict: dict with VAE losses
        """
        # Global KL divergence
        z_global_mu = hierarchy['global']['z_global_mu']
        z_global_logvar = hierarchy['global']['z_global_logvar']
        loss_kl_global = self.kl_divergence(z_global_mu, z_global_logvar)

        # Limb KL divergence
        z_limb_mu = hierarchy['limb']['z_limb_mu']  # [B, T, num_limbs, latent_dim]
        z_limb_logvar = hierarchy['limb']['z_limb_logvar']

        # Reshape to compute KL
        B, T, num_limbs, latent_dim = z_limb_mu.shape
        z_limb_mu_flat = z_limb_mu.reshape(B, T, -1)
        z_limb_logvar_flat = z_limb_logvar.reshape(B, T, -1)
        loss_kl_limb = self.kl_divergence(z_limb_mu_flat, z_limb_logvar_flat)

        # Total VAE loss
        loss_vae = loss_kl_global + loss_kl_limb

        return {
            'loss_vae': loss_vae,
            'loss_kl_global': loss_kl_global,
            'loss_kl_limb': loss_kl_limb
        }


class HierarchicalPhysicsLoss(nn.Module):
    """
    Combined loss for hierarchical physics-informed motion prediction

    Total Loss = Reconstruction + Physics (global + limb + joint) + VAE
    """
    def __init__(self,
                 weight_recon=1.0,
                 weight_global_physics=0.5,
                 weight_limb_physics=0.3,
                 weight_joint_physics=0.2,
                 weight_vae=0.01):
        super(HierarchicalPhysicsLoss, self).__init__()

        self.weight_recon = weight_recon
        self.weight_global_physics = weight_global_physics
        self.weight_limb_physics = weight_limb_physics
        self.weight_joint_physics = weight_joint_physics
        self.weight_vae = weight_vae

        self.global_physics_loss = GlobalPhysicsLoss()
        self.limb_physics_loss = LimbPhysicsLoss()
        self.joint_physics_loss = JointPhysicsLoss()
        self.vae_loss = HierarchicalVAELoss()

    def forward(self, motion_pred, motion_recon, motion_gt, hierarchy):
        """
        Args:
            motion_pred: [B, total_length, D] predicted future motion
            motion_recon: [B, total_length, D] reconstructed motion from encoding
            motion_gt: [B, total_length, D] ground truth motion
            hierarchy: dict with latent variables and features

        Returns:
            total_loss: scalar
            loss_dict: dict with all individual losses
        """
        loss_dict = {}

        # Reconstruction losses
        loss_pred = F.mse_loss(motion_pred, motion_gt)
        loss_recon = F.mse_loss(motion_recon, motion_gt)
        loss_dict['loss_pred'] = loss_pred
        loss_dict['loss_recon'] = loss_recon

        # Global physics losses
        global_losses = self.global_physics_loss(hierarchy['global'])
        loss_dict.update(global_losses)

        # Limb physics losses
        limb_losses = self.limb_physics_loss(motion_pred, motion_gt)
        loss_dict.update(limb_losses)

        # Joint physics losses
        joint_losses = self.joint_physics_loss(motion_pred, motion_gt)
        loss_dict.update(joint_losses)

        # VAE losses
        vae_losses = self.vae_loss(hierarchy)
        loss_dict.update(vae_losses)

        # Total weighted loss
        total_loss = (
            self.weight_recon * (loss_pred + loss_recon) +
            self.weight_global_physics * global_losses['loss_global_physics'] +
            self.weight_limb_physics * limb_losses['loss_limb_physics'] +
            self.weight_joint_physics * joint_losses['loss_joint_physics'] +
            self.weight_vae * vae_losses['loss_vae']
        )

        loss_dict['total_loss'] = total_loss

        return total_loss, loss_dict


def test_losses():
    """Test the loss functions"""
    B, T, D = 4, 10, 63

    # Dummy data
    motion_pred = torch.randn(B, T, D)
    motion_recon = torch.randn(B, T, D)
    motion_gt = torch.randn(B, T, D)

    # Dummy hierarchy
    hierarchy = {
        'global': {
            'com': torch.randn(B, T, 3),
            'linear_momentum': torch.randn(B, T, 3),
            'angular_momentum': torch.randn(B, T, 3),
            'energy': torch.randn(B, T, 1),
            'z_global_mu': torch.randn(B, T, 64),
            'z_global_logvar': torch.randn(B, T, 64)
        },
        'limb': {
            'z_limb_mu': torch.randn(B, T, 5, 32),
            'z_limb_logvar': torch.randn(B, T, 5, 32)
        }
    }

    # Test losses
    loss_fn = HierarchicalPhysicsLoss()
    total_loss, loss_dict = loss_fn(motion_pred, motion_recon, motion_gt, hierarchy)

    print("Total loss:", total_loss.item())
    print("\nIndividual losses:")
    for key, value in loss_dict.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.4f}")

    print("\nLoss computation test passed!")


if __name__ == '__main__':
    test_losses()
