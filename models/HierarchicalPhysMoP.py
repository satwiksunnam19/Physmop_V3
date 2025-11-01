"""
Hierarchical PhysMoP: Integrating Hierarchical Latent Dynamics with PhysMoP

Novel Architecture:
    PhysMoP (Data + Physics + Fusion) + Hierarchical Latent Dynamics

Key Innovation:
    - PhysMoP provides local physics constraints and data-driven predictions
    - Hierarchical model provides global physics understanding
    - Adaptive fusion at multiple scales
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.PhysMoP import PhysMoP, Regression
from models.HierarchicalPhysics import HierarchicalLatentDynamics
from models.HierarchicalLosses import HierarchicalPhysicsLoss

import config
import constants


class HierarchicalAdaptiveFusion(nn.Module):
    """
    Multi-scale adaptive fusion combining:
    1. PhysMoP data-driven prediction
    2. PhysMoP physics prediction
    3. Hierarchical latent dynamics prediction

    Uses hierarchical information to guide fusion weights
    """
    def __init__(self, input_dim=63, hidden_dim=256):
        super(HierarchicalAdaptiveFusion, self).__init__()

        # Fusion network that considers all three predictions
        self.fusion_mlp = nn.Sequential(
            nn.Linear(input_dim * 3 + 64, hidden_dim),  # 3 predictions + global latent
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)  # 3 weights (data, physics, hierarchical)
        )

        # Global physics consistency scorer
        self.physics_scorer = nn.Sequential(
            nn.Linear(10, 128),  # Global physics features (CoM, momentum, etc.)
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, pred_data, pred_physics, pred_hierarchical,
                z_global, global_features):
        """
        Args:
            pred_data: [B, T, D] data-driven prediction
            pred_physics: [B, T, D] physics prediction
            pred_hierarchical: [B, T, D] hierarchical prediction
            z_global: [B, T, 64] global latent features
            global_features: [B, T, 10] global physics features

        Returns:
            pred_fused: [B, T, D] fused prediction
            weights: [B, T, 3] fusion weights
        """
        B, T, D = pred_data.shape

        # Concatenate all predictions and global features
        combined = torch.cat([
            pred_data, pred_physics, pred_hierarchical, z_global
        ], dim=-1)

        # Compute fusion weights
        fusion_logits = self.fusion_mlp(combined)  # [B, T, 3]
        weights = F.softmax(fusion_logits, dim=-1)  # [B, T, 3]

        # Score physics consistency
        physics_score = self.physics_scorer(global_features)  # [B, T, 1]

        # Adjust weights based on physics consistency
        # Higher physics score -> favor physics/hierarchical over data
        weights_adjusted = weights.clone()
        weights_adjusted[:, :, 0] = weights[:, :, 0] * (1 - physics_score.squeeze(-1))  # data
        weights_adjusted[:, :, 1] = weights[:, :, 1] * physics_score.squeeze(-1)  # physics
        weights_adjusted[:, :, 2] = weights[:, :, 2] * physics_score.squeeze(-1)  # hierarchical

        # Renormalize
        weights_adjusted = weights_adjusted / (weights_adjusted.sum(dim=-1, keepdim=True) + 1e-8)

        # Fuse predictions
        pred_fused = (weights_adjusted[:, :, 0:1] * pred_data +
                     weights_adjusted[:, :, 1:2] * pred_physics +
                     weights_adjusted[:, :, 2:3] * pred_hierarchical)

        return pred_fused, weights_adjusted


class HierarchicalPhysMoP(nn.Module):
    """
    Main model combining PhysMoP with Hierarchical Latent Dynamics

    Architecture:
        1. PhysMoP branch (data + physics)
        2. Hierarchical latent dynamics branch
        3. Hierarchical adaptive fusion

    Training strategy:
        Stage 1: Train PhysMoP (data + physics)
        Stage 2: Train hierarchical model
        Stage 3: Train adaptive fusion (freeze PhysMoP and hierarchical)
        Stage 4: Fine-tune end-to-end
    """
    def __init__(self,
                 hist_length=config.hist_length,
                 use_physmop=True,
                 use_hierarchical=True,
                 use_adaptive_fusion=True):
        super(HierarchicalPhysMoP, self).__init__()

        self.hist_length = hist_length
        self.use_physmop = use_physmop
        self.use_hierarchical = use_hierarchical
        self.use_adaptive_fusion = use_adaptive_fusion

        # PhysMoP model
        if use_physmop:
            self.physmop = PhysMoP(
                hist_length=hist_length,
                physics=True,
                data=True,
                fusion=True
            )

        # Hierarchical latent dynamics
        if use_hierarchical:
            self.hierarchical = HierarchicalLatentDynamics(
                input_dim=63,
                global_latent_dim=64,
                limb_latent_dim=32,
                hidden_dim=512
            )

        # Adaptive fusion
        if use_adaptive_fusion:
            self.adaptive_fusion = HierarchicalAdaptiveFusion(
                input_dim=63,
                hidden_dim=256
            )

        # Loss function
        self.loss_fn = HierarchicalPhysicsLoss(
            weight_recon=1.0,
            weight_global_physics=0.5,
            weight_limb_physics=0.3,
            weight_joint_physics=0.2,
            weight_vae=0.01
        )

    def forward(self, motion_input, gt_motion=None, mode='train'):
        """
        Args:
            motion_input: [B, hist_length, D]
            gt_motion: [B, total_length, D]
            mode: 'train' or 'test'

        Returns:
            predictions: dict with all predictions
            losses: dict with all losses (only in train mode)
        """
        B, hist_length, D = motion_input.shape
        device = motion_input.device

        predictions = {}
        losses = {}

        # 1. PhysMoP predictions
        if self.use_physmop and gt_motion is not None:
            physmop_outputs = self.physmop.forward_dynamics(
                gt_mesh=None,
                gt_q=gt_motion,
                gt_q_ddot=None,
                gt_M_inv=None,
                gt_JcT=None,
                device=device,
                mode=mode
            )

            motion_pred_data = physmop_outputs[0]
            motion_pred_physics_gt = physmop_outputs[1]
            motion_pred_physics_pred = physmop_outputs[2]
            motion_pred_fusion = physmop_outputs[3]

            predictions['physmop_data'] = motion_pred_data
            predictions['physmop_physics'] = motion_pred_physics_pred
            predictions['physmop_fusion'] = motion_pred_fusion
        else:
            # Create dummy predictions if PhysMoP not used
            total_length = config.total_length if gt_motion is not None else hist_length + config.pred_length
            motion_pred_data = torch.zeros(B, total_length, D).to(device)
            motion_pred_physics_pred = torch.zeros(B, total_length, D).to(device)
            motion_pred_fusion = torch.zeros(B, total_length, D).to(device)

        # 2. Hierarchical predictions
        if self.use_hierarchical:
            if mode == 'train' and gt_motion is not None:
                motion_pred_hier, motion_recon_hier, hierarchy = self.hierarchical(
                    motion_input, gt_motion, mode='train'
                )
            else:
                motion_pred_hier, _, hierarchy = self.hierarchical(
                    motion_input, gt_motion=None, mode='test'
                )
                motion_recon_hier = None
                hierarchy = None

            predictions['hierarchical'] = motion_pred_hier
            predictions['hierarchical_recon'] = motion_recon_hier
            predictions['hierarchy'] = hierarchy
        else:
            motion_pred_hier = torch.zeros_like(motion_pred_data)
            hierarchy = None

        # 3. Adaptive fusion
        if self.use_adaptive_fusion and self.use_hierarchical and self.use_physmop:
            # Extract global features for fusion
            if hierarchy is not None:
                z_global = hierarchy['z_global']
                global_features = hierarchy['global']['global_features']
            else:
                # Create dummy features for test mode
                z_global = torch.zeros(B, motion_pred_data.shape[1], 64).to(device)
                global_features = torch.zeros(B, motion_pred_data.shape[1], 10).to(device)

            pred_fused, fusion_weights = self.adaptive_fusion(
                motion_pred_data,
                motion_pred_physics_pred,
                motion_pred_hier,
                z_global,
                global_features
            )

            predictions['final_fused'] = pred_fused
            predictions['fusion_weights'] = fusion_weights
        else:
            # Default to PhysMoP fusion if adaptive fusion not used
            if self.use_physmop:
                predictions['final_fused'] = motion_pred_fusion
            elif self.use_hierarchical:
                predictions['final_fused'] = motion_pred_hier
            else:
                predictions['final_fused'] = motion_input

        # 4. Compute losses (training only)
        if mode == 'train' and gt_motion is not None:
            # Hierarchical losses
            if self.use_hierarchical and hierarchy is not None:
                total_loss_hier, loss_dict_hier = self.loss_fn(
                    motion_pred_hier,
                    motion_recon_hier,
                    gt_motion,
                    hierarchy
                )
                losses.update(loss_dict_hier)

            # PhysMoP losses (keypoint and pose losses)
            if self.use_physmop:
                # Keypoint loss
                loss_keypoint = F.mse_loss(motion_pred_data, gt_motion)
                losses['loss_keypoint_data'] = loss_keypoint

                # Physics prediction loss
                loss_physics = F.mse_loss(motion_pred_physics_pred, gt_motion)
                losses['loss_keypoint_physics'] = loss_physics

            # Final fusion loss
            if 'final_fused' in predictions:
                loss_final = F.mse_loss(predictions['final_fused'], gt_motion)
                losses['loss_final'] = loss_final

            # Total loss
            total_loss = sum([v for k, v in losses.items() if 'loss' in k and isinstance(v, torch.Tensor)])
            losses['total_loss'] = total_loss

        return predictions, losses

    def freeze_physmop(self):
        """Freeze PhysMoP parameters for fusion training"""
        if self.use_physmop:
            for param in self.physmop.parameters():
                param.requires_grad = False

    def freeze_hierarchical(self):
        """Freeze hierarchical model for fusion training"""
        if self.use_hierarchical:
            for param in self.hierarchical.parameters():
                param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters for end-to-end training"""
        for param in self.parameters():
            param.requires_grad = True


def test_hierarchical_physmop():
    """Test the integrated model"""
    print("Testing Hierarchical PhysMoP...")

    B, hist_length, total_length, D = 4, 10, 25, 63

    model = HierarchicalPhysMoP(
        hist_length=hist_length,
        use_physmop=True,
        use_hierarchical=True,
        use_adaptive_fusion=True
    )

    motion_input = torch.randn(B, hist_length, D)
    gt_motion = torch.randn(B, total_length, D)

    # Test training mode
    predictions, losses = model(motion_input, gt_motion, mode='train')

    print("\n=== Predictions ===")
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.shape}")
        elif key == 'hierarchy' and value is not None:
            print(f"{key}: dict with global and limb features")

    print("\n=== Losses ===")
    for key, value in losses.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.item():.4f}")

    # Test inference mode
    print("\n=== Testing Inference Mode ===")
    predictions_test, losses_test = model(motion_input, mode='test')

    print("\nFinal prediction shape:", predictions_test['final_fused'].shape)

    print("\n✓ Hierarchical PhysMoP test passed!")


if __name__ == '__main__':
    test_hierarchical_physmop()
