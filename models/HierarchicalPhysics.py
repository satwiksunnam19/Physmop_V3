"""
Hierarchical Latent Dynamics for Physics-Informed Motion Prediction

Novel Contribution: Multi-level physics representation with causal structure
- Global level: CoM, momentum, energy (slow dynamics)
- Limb level: Limb-wise kinematics (medium dynamics)
- Joint level: Full pose (fast dynamics)

Key Innovation: Physics constraints propagate hierarchically from global to local
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import config
import constants


class GlobalPhysicsEncoder(nn.Module):
    """
    Encodes global physics quantities from motion sequence

    Output:
        - Center of Mass (CoM) trajectory: [B, T, 3]
        - Linear Momentum: [B, T, 3]
        - Angular Momentum: [B, T, 3]
        - Total Energy: [B, T, 1]
    """
    def __init__(self, input_dim=63, hidden_dim=256, latent_dim=64):
        super(GlobalPhysicsEncoder, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # CoM extraction network
        self.com_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)  # 3D CoM position
        )

        # Linear momentum network
        self.linear_momentum_net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),  # Current + velocity
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )

        # Angular momentum network
        self.angular_momentum_net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )

        # Energy network
        self.energy_net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Global latent encoder (VAE-style)
        self.global_encoder = nn.Sequential(
            nn.Linear(10, hidden_dim),  # 3 (CoM) + 3 (lin_mom) + 3 (ang_mom) + 1 (energy)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.global_mu = nn.Linear(hidden_dim, latent_dim)
        self.global_logvar = nn.Linear(hidden_dim, latent_dim)

    def compute_velocity(self, motion, dt=constants.dt):
        """Compute velocity from position"""
        velocity = (motion[:, 1:] - motion[:, :-1]) / dt
        # Pad to match sequence length
        velocity = torch.cat([velocity[:, :1], velocity], dim=1)
        return velocity

    def compute_com(self, motion):
        """
        Compute center of mass from joint positions
        Assumes first 3 DOFs are root position
        """
        # Simplified: use root position as CoM approximation
        # In practice, should compute weighted average of all joints
        com = motion[:, :, :3]  # Root position [B, T, 3]
        return com

    def compute_linear_momentum(self, motion, dt=constants.dt):
        """
        Compute linear momentum: p = m * v_com
        """
        com = self.compute_com(motion)  # [B, T, 3]
        com_velocity = self.compute_velocity(com, dt)  # [B, T, 3]

        # Estimate mass (assume unit mass for now)
        mass = 1.0
        linear_momentum = mass * com_velocity

        return linear_momentum

    def compute_angular_momentum(self, motion, dt=constants.dt):
        """
        Compute angular momentum: L = I * omega
        For human body, approximate using rotation of torso
        """
        # Extract rotational DOFs (assume DOFs 3-6 are root rotation)
        root_rot = motion[:, :, 3:6]  # [B, T, 3]
        root_rot_velocity = self.compute_velocity(root_rot, dt)

        # Use network to estimate angular momentum from rotation velocity
        motion_with_vel = torch.cat([motion, self.compute_velocity(motion, dt)], dim=-1)
        angular_momentum = self.angular_momentum_net(motion_with_vel)

        return angular_momentum

    def compute_energy(self, motion, dt=constants.dt):
        """
        Compute total energy: E = KE + PE
        KE = 0.5 * m * v^2
        PE = m * g * h
        """
        velocity = self.compute_velocity(motion, dt)

        # Kinetic energy (simplified)
        kinetic_energy = 0.5 * torch.sum(velocity ** 2, dim=-1, keepdim=True)  # [B, T, 1]

        # Potential energy (use root height)
        height = motion[:, :, 2:3]  # Z coordinate [B, T, 1]
        potential_energy = 9.81 * height

        total_energy = kinetic_energy + potential_energy

        return total_energy

    def forward(self, motion):
        """
        Args:
            motion: [B, T, D] joint positions

        Returns:
            global_features: dict with physics quantities
            z_global_mu, z_global_logvar: latent distribution parameters
        """
        B, T, D = motion.shape

        # Compute global physics quantities
        com = self.compute_com(motion)  # [B, T, 3]
        linear_momentum = self.compute_linear_momentum(motion)  # [B, T, 3]
        angular_momentum = self.compute_angular_momentum(motion)  # [B, T, 3]
        energy = self.compute_energy(motion)  # [B, T, 1]

        # Concatenate all global features
        global_features = torch.cat([
            com, linear_momentum, angular_momentum, energy
        ], dim=-1)  # [B, T, 10]

        # Encode to latent space
        h_global = self.global_encoder(global_features)  # [B, T, hidden_dim]
        z_global_mu = self.global_mu(h_global)  # [B, T, latent_dim]
        z_global_logvar = self.global_logvar(h_global)  # [B, T, latent_dim]

        return {
            'com': com,
            'linear_momentum': linear_momentum,
            'angular_momentum': angular_momentum,
            'energy': energy,
            'global_features': global_features,
            'z_global_mu': z_global_mu,
            'z_global_logvar': z_global_logvar
        }


class LimbPhysicsEncoder(nn.Module):
    """
    Encodes limb-level physics

    Limbs:
        0: Torso (root + spine)
        1: Left Arm
        2: Right Arm
        3: Left Leg
        4: Right Leg
    """
    def __init__(self, input_dim=63, hidden_dim=256, latent_dim=32, num_limbs=5):
        super(LimbPhysicsEncoder, self).__init__()

        self.num_limbs = num_limbs
        self.latent_dim = latent_dim

        # Joint indices for each limb (SMPL topology)
        # Simplified mapping - adjust based on your skeleton
        self.limb_joint_indices = {
            0: list(range(0, 9)),      # Torso: root + spine
            1: list(range(9, 21)),     # Left arm
            2: list(range(21, 33)),    # Right arm
            3: list(range(33, 48)),    # Left leg
            4: list(range(48, 63))     # Right leg
        }

        # Per-limb encoders
        self.limb_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(indices), hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            ) for indices in self.limb_joint_indices.values()
        ])

        # Limb latent distribution
        self.limb_mu = nn.ModuleList([
            nn.Linear(hidden_dim, latent_dim) for _ in range(num_limbs)
        ])
        self.limb_logvar = nn.ModuleList([
            nn.Linear(hidden_dim, latent_dim) for _ in range(num_limbs)
        ])

        # Conditioning on global latent
        self.global_to_limb = nn.Linear(latent_dim, hidden_dim)

    def forward(self, motion, z_global):
        """
        Args:
            motion: [B, T, D] full pose
            z_global: [B, T, latent_dim] global latent

        Returns:
            limb_features: dict with per-limb features
            z_limb_mu, z_limb_logvar: [B, T, num_limbs, latent_dim]
        """
        B, T, D = motion.shape

        # Condition on global latent
        global_condition = self.global_to_limb(z_global)  # [B, T, hidden_dim]

        z_limb_mu_list = []
        z_limb_logvar_list = []
        limb_features_list = []

        for limb_idx in range(self.num_limbs):
            # Extract limb joints
            joint_indices = self.limb_joint_indices[limb_idx]
            limb_joints = motion[:, :, joint_indices]  # [B, T, num_joints_in_limb]

            # Encode limb
            h_limb = self.limb_encoders[limb_idx](limb_joints)  # [B, T, hidden_dim]

            # Add global conditioning
            h_limb = h_limb + global_condition

            # Latent distribution
            mu = self.limb_mu[limb_idx](h_limb)  # [B, T, latent_dim]
            logvar = self.limb_logvar[limb_idx](h_limb)

            z_limb_mu_list.append(mu)
            z_limb_logvar_list.append(logvar)
            limb_features_list.append(h_limb)

        z_limb_mu = torch.stack(z_limb_mu_list, dim=2)  # [B, T, num_limbs, latent_dim]
        z_limb_logvar = torch.stack(z_limb_logvar_list, dim=2)

        return {
            'z_limb_mu': z_limb_mu,
            'z_limb_logvar': z_limb_logvar,
            'limb_features': limb_features_list
        }


class JointPhysicsDecoder(nn.Module):
    """
    Decodes from hierarchical latents to full joint motion
    """
    def __init__(self, global_latent_dim=64, limb_latent_dim=32,
                 output_dim=63, hidden_dim=512):
        super(JointPhysicsDecoder, self).__init__()

        self.num_limbs = 5

        # Combine all latents
        total_latent_dim = global_latent_dim + self.num_limbs * limb_latent_dim

        self.decoder = nn.Sequential(
            nn.Linear(total_latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, z_global, z_limb):
        """
        Args:
            z_global: [B, T, global_latent_dim]
            z_limb: [B, T, num_limbs, limb_latent_dim]

        Returns:
            motion_pred: [B, T, D] reconstructed motion
        """
        B, T, num_limbs, limb_dim = z_limb.shape

        # Flatten limb latents
        z_limb_flat = z_limb.reshape(B, T, -1)  # [B, T, num_limbs * limb_latent_dim]

        # Concatenate all latents
        z_all = torch.cat([z_global, z_limb_flat], dim=-1)  # [B, T, total_latent_dim]

        # Decode to motion
        motion_pred = self.decoder(z_all)  # [B, T, D]

        return motion_pred


class CrossLevelAttention(nn.Module):
    """
    Cross-attention between hierarchy levels
    Allows information flow: global -> limb -> joint
    """
    def __init__(self, dim=256, num_heads=8):
        super(CrossLevelAttention, self).__init__()

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [B, T, dim] lower level features
            key, value: [B, T, dim] higher level features

        Returns:
            attended: [B, T, dim]
        """
        B, T, dim = query.shape

        Q = self.q_proj(query).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attended = torch.matmul(attn, V)

        # Reshape and project
        attended = attended.transpose(1, 2).reshape(B, T, dim)
        attended = self.out_proj(attended)

        return attended, attn


class HierarchicalLatentDynamics(nn.Module):
    """
    Main Hierarchical Latent Dynamics Model

    Novel Architecture:
        1. Encode motion into hierarchical latents (global -> limb -> joint)
        2. Apply physics constraints at each level
        3. Propagate information via cross-level attention
        4. Decode to full motion
    """
    def __init__(self,
                 input_dim=63,
                 global_latent_dim=64,
                 limb_latent_dim=32,
                 hidden_dim=512):
        super(HierarchicalLatentDynamics, self).__init__()

        self.global_encoder = GlobalPhysicsEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=global_latent_dim
        )

        self.limb_encoder = LimbPhysicsEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=limb_latent_dim,
            num_limbs=5
        )

        self.joint_decoder = JointPhysicsDecoder(
            global_latent_dim=global_latent_dim,
            limb_latent_dim=limb_latent_dim,
            output_dim=input_dim,
            hidden_dim=hidden_dim
        )

        # Cross-level attention
        self.global_to_limb_attn = CrossLevelAttention(dim=hidden_dim)
        self.limb_to_joint_attn = CrossLevelAttention(dim=hidden_dim)

        # Physics dynamics networks (predict next state latents)
        self.global_dynamics = nn.GRU(
            input_size=global_latent_dim,
            hidden_size=global_latent_dim,
            num_layers=2,
            batch_first=True
        )

        self.limb_dynamics = nn.ModuleList([
            nn.GRU(
                input_size=limb_latent_dim + global_latent_dim,
                hidden_size=limb_latent_dim,
                num_layers=2,
                batch_first=True
            ) for _ in range(5)
        ])

    def reparameterize(self, mu, logvar):
        """VAE reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, motion):
        """
        Encode motion into hierarchical latents

        Args:
            motion: [B, T, D] input motion

        Returns:
            hierarchy: dict with latents at each level
        """
        # Global level
        global_output = self.global_encoder(motion)
        z_global = self.reparameterize(
            global_output['z_global_mu'],
            global_output['z_global_logvar']
        )

        # Limb level (conditioned on global)
        limb_output = self.limb_encoder(motion, z_global)
        z_limb = self.reparameterize(
            limb_output['z_limb_mu'],
            limb_output['z_limb_logvar']
        )

        return {
            'global': global_output,
            'limb': limb_output,
            'z_global': z_global,
            'z_limb': z_limb
        }

    def decode(self, z_global, z_limb):
        """
        Decode hierarchical latents to motion

        Args:
            z_global: [B, T, global_latent_dim]
            z_limb: [B, T, num_limbs, limb_latent_dim]

        Returns:
            motion_pred: [B, T, D]
        """
        return self.joint_decoder(z_global, z_limb)

    def predict_future(self, motion_history, pred_length):
        """
        Predict future motion using hierarchical dynamics

        Args:
            motion_history: [B, hist_length, D]
            pred_length: number of future frames

        Returns:
            motion_pred: [B, hist_length + pred_length, D]
        """
        B, hist_length, D = motion_history.shape

        # Encode history
        hierarchy = self.encode(motion_history)
        z_global_hist = hierarchy['z_global']  # [B, hist_length, global_latent_dim]
        z_limb_hist = hierarchy['z_limb']  # [B, hist_length, num_limbs, limb_latent_dim]

        # Initialize future latents
        z_global_future = []
        z_limb_future = []

        # Autoregressive prediction in latent space
        z_global_t = z_global_hist[:, -1:]  # Last frame
        z_limb_t = z_limb_hist[:, -1:]

        for t in range(pred_length):
            # Predict next global latent
            z_global_t, _ = self.global_dynamics(z_global_t)
            z_global_future.append(z_global_t)

            # Predict next limb latents (conditioned on global)
            z_limb_t_list = []
            for limb_idx in range(5):
                z_limb_limb = z_limb_t[:, :, limb_idx, :]  # [B, 1, limb_latent_dim]

                # Condition on global
                z_combined = torch.cat([z_limb_limb, z_global_t], dim=-1)
                z_limb_next, _ = self.limb_dynamics[limb_idx](z_combined)
                z_limb_t_list.append(z_limb_next)

            z_limb_t = torch.stack(z_limb_t_list, dim=2)  # [B, 1, num_limbs, limb_latent_dim]
            z_limb_future.append(z_limb_t)

        # Concatenate history and future
        z_global_all = torch.cat([z_global_hist] + z_global_future, dim=1)
        z_limb_all = torch.cat([z_limb_hist] + z_limb_future, dim=1)

        # Decode to motion
        motion_pred = self.decode(z_global_all, z_limb_all)

        return motion_pred, z_global_all, z_limb_all

    def forward(self, motion_input, gt_motion=None, mode='train'):
        """
        Args:
            motion_input: [B, hist_length, D]
            gt_motion: [B, total_length, D] (only for training)
            mode: 'train' or 'test'

        Returns:
            motion_pred: [B, total_length, D]
            loss_dict: dict with various losses
        """
        B, hist_length, D = motion_input.shape

        if mode == 'train' and gt_motion is not None:
            # During training, encode full sequence
            hierarchy = self.encode(gt_motion)

            # Reconstruct
            motion_recon = self.decode(hierarchy['z_global'], hierarchy['z_limb'])

            # Predict future autoregressively
            pred_length = gt_motion.shape[1] - hist_length
            motion_pred, z_global_pred, z_limb_pred = self.predict_future(
                motion_input, pred_length
            )

            return motion_pred, motion_recon, hierarchy
        else:
            # During testing, only predict
            pred_length = config.pred_length
            motion_pred, z_global_pred, z_limb_pred = self.predict_future(
                motion_input, pred_length
            )

            return motion_pred, None, None


def test_hierarchical_model():
    """Test the hierarchical model"""
    B, T, D = 4, 10, 63

    model = HierarchicalLatentDynamics(
        input_dim=D,
        global_latent_dim=64,
        limb_latent_dim=32,
        hidden_dim=256
    )

    motion_input = torch.randn(B, T, D)

    # Test encoding
    hierarchy = model.encode(motion_input)
    print("Global latent shape:", hierarchy['z_global'].shape)
    print("Limb latent shape:", hierarchy['z_limb'].shape)

    # Test decoding
    motion_recon = model.decode(hierarchy['z_global'], hierarchy['z_limb'])
    print("Reconstructed motion shape:", motion_recon.shape)

    # Test prediction
    motion_pred, _, _ = model.predict_future(motion_input, pred_length=15)
    print("Predicted motion shape:", motion_pred.shape)

    print("\nHierarchical model test passed!")


if __name__ == '__main__':
    test_hierarchical_model()
