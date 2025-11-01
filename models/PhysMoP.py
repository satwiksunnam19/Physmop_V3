import os 
import copy
from easydict import EasyDict as edict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.siMLPe_mlp import build_mlps
from einops.layers.torch import Rearrange

from utils.utils import remove_singlular_batch, smoothness_constraint, compute_velocity_batch
from utils.contact_utils import compute_contact_constrained_dynamics, compute_contact_forces_from_constraints

import config
import constants

class Fusion(nn.Module):
    def __init__(self):
        super(Fusion, self).__init__()

        seq_len = config.pred_length
        config.motion_mlp.seq_len = config.hist_length
        config.motion_mlp.num_layers = 16

        self.arr0 = Rearrange('b n d -> b d n')
        self.arr1 = Rearrange('b d n -> b n d')

        self.motion_fc_in_data = nn.Linear(config.dim, config.dim)
        self.motion_mlp_fusion_data = build_mlps(config.motion_mlp)
        self.motion_fc_in_physics = nn.Linear(config.dim, config.dim)
        self.motion_mlp_fusion_physics = build_mlps(config.motion_mlp)
        self.motion_fc_out = nn.Linear(config.dim*3, 1)

        # self.motion_fusion_feats = nn.Linear(config.dim, 1)

    def forward(self, motion_pred_data, motion_pred_physics, motion_feats, t):

        motion_fusion_feats_data = self.motion_fc_in_data(motion_pred_data)
        motion_fusion_feats_data = self.arr0(motion_fusion_feats_data)
        motion_fusion_feats_data = self.arr1(self.motion_mlp_fusion_data(motion_fusion_feats_data))

        motion_fusion_feats_physics = self.motion_fc_in_physics(motion_pred_physics)
        motion_fusion_feats_physics = self.arr0(motion_fusion_feats_physics)
        motion_fusion_feats_physics = self.arr1(self.motion_mlp_fusion_physics(motion_fusion_feats_physics))

        motion_fusion_feats = torch.cat([motion_fusion_feats_data, motion_fusion_feats_physics, motion_feats], dim=2) + t.unsqueeze(2)

        motion_fusion_feats = self.motion_fc_out(motion_fusion_feats) 

        return motion_fusion_feats

class Regression(nn.Module):
    def __init__(self, physics=True, data=True):
        super(Regression, self).__init__()

        self.physics = physics
        self.data = data

        self.arr0 = Rearrange('b n d -> b d n')
        self.arr1 = Rearrange('b d n -> b n d')

        """Dataset Config"""
        ## data-driven branch
        config.motion_mlp.seq_len = config.hist_length
        config.motion_mlp.num_layers = 48        
        self.motion_fc_in = nn.Linear(config.dim, config.dim)
        self.motion_mlp = build_mlps(config.motion_mlp)
        self.motion_fc_out = nn.Linear(config.dim, config.dim)

        ## physics branch
        config.motion_mlp.seq_len = 3
        config.motion_mlp.num_layers = 16
        self.motion_mlp_ode = build_mlps(config.motion_mlp)
        self.motion_feats_fc = nn.Linear(config.hist_length*config.dim, config.dim)

        z = config.dim*4
        Jactuation_layer_size = [z, 512, 256, 63]
        C_layer_size = [z, 512, 256, 63]
        M_layer_size = [z, 512, 512, 63*32]

        self.jactuation_net_FC1 = nn.Linear(Jactuation_layer_size[0], Jactuation_layer_size[1])
        self.jactuation_net_relu1 = nn.ReLU()
        self.jactuation_net_FC2 = nn.Linear(Jactuation_layer_size[1], Jactuation_layer_size[2])
        self.jactuation_net_relu2 = nn.ReLU()
        self.jactuation_net_FC3 = nn.Linear(Jactuation_layer_size[2], Jactuation_layer_size[3])

        self.M_net_FC1 = nn.Linear(M_layer_size[0], M_layer_size[1])
        self.M_net_relu1 = nn.ReLU()
        self.M_net_FC2 = nn.Linear(M_layer_size[1], M_layer_size[2])
        self.M_net_relu2 = nn.ReLU()
        self.M_net_FC3 = nn.Linear(M_layer_size[2], M_layer_size[3])

        self.C_net_FC1 = nn.Linear(C_layer_size[0], C_layer_size[1])
        self.C_net_relu1 = nn.ReLU()
        self.C_net_FC2 = nn.Linear(C_layer_size[1], C_layer_size[2])
        self.C_net_relu2 = nn.ReLU()
        self.C_net_FC3 = nn.Linear(C_layer_size[2], C_layer_size[3])

        # fusion
        self.fusion_net = Fusion()
        
        # Contact detection and contact-constrained physics
        from models.ContactDetector import ContactDetector
        self.contact_detector = ContactDetector(input_dim=config.dim, num_contacts=6)
        
        # Contact force estimation network
        z_contact = config.dim*4 + 6  # Add contact information
        self.contact_force_net_FC1 = nn.Linear(z_contact, 512)
        self.contact_force_net_relu1 = nn.ReLU()
        self.contact_force_net_FC2 = nn.Linear(512, 256)
        self.contact_force_net_relu2 = nn.ReLU()
        self.contact_force_net_FC3 = nn.Linear(256, 6*3)  # 6 contacts, 3D forces

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-8)
        nn.init.constant_(self.motion_fc_out.bias, 0)

    def physics_forward(self, motion_feats_all, motion_current, B, D, vertices=None):

        feature_state = self.motion_fc_in(motion_current)
        feature_state = self.arr0(feature_state)
        feature_state = self.motion_mlp_ode(feature_state)
        feature_state = self.arr1(feature_state).reshape([B, 3*D])
        feature_t = torch.cat([motion_feats_all, feature_state], dim=1)

        # jactuation estimation
        x_jactuation = self.jactuation_net_FC1(feature_t.clone())
        x_jactuation = self.jactuation_net_relu1(x_jactuation)
        x_jactuation = self.jactuation_net_FC2(x_jactuation)
        x_jactuation = self.jactuation_net_relu2(x_jactuation)
        pred_jactuation = self.jactuation_net_FC3(x_jactuation.clone())

        # mass estimation
        x_M = self.M_net_FC1(feature_t.clone())
        x_M = self.M_net_relu1(x_M)
        x_M = self.M_net_FC2(x_M)
        x_M = self.M_net_relu2(x_M)
        pred_M_vector = self.M_net_FC3(x_M.clone())

        # C estimation
        x_C = self.C_net_FC1(feature_t.clone())
        x_C = self.C_net_relu1(x_C)
        x_C = self.C_net_FC2(x_C)
        x_C = self.C_net_relu2(x_C)
        pred_C = self.C_net_FC3(x_C.clone())

        pred_M_inv = torch.zeros((B, D, D)).float().to(feature_state.device)
        tril_indices = torch.tril_indices(row=D, col=D, offset=0)
        pred_M_inv[:,tril_indices[0], tril_indices[1]] = pred_M_vector
        pred_M_inv[:,tril_indices[1], tril_indices[0]] = pred_M_vector
        
        # Contact-aware physics: Detect contacts and apply constraints
        contact_probs = None
        contact_forces = None
        
        if vertices is not None:
            # Detect contacts from current motion state
            motion_current_expanded = motion_current.unsqueeze(1)  # [B, 1, D]
            contact_probs, contact_forces = self.contact_detector(motion_current_expanded, vertices)
            contact_probs = contact_probs.squeeze(1)  # [B, num_contacts]
            contact_forces = contact_forces.squeeze(1)  # [B, num_contacts, 3]
            
            # Estimate additional contact forces from physics
            contact_feature_t = torch.cat([feature_t, contact_probs], dim=1)
            pred_contact_forces_raw = self.contact_force_net_FC3(
                self.contact_force_net_relu2(
                    self.contact_force_net_FC2(
                        self.contact_force_net_relu1(
                            self.contact_force_net_FC1(contact_feature_t)
                        )
                    )
                )
            )
            pred_contact_forces = pred_contact_forces_raw.view(B, 6, 3)  # [B, 6, 3]
            
            # Apply contact constraints
            contact_mask = contact_probs > 0.5  # [B, num_contacts]
            q_dot_current = motion_current[:, 1:] - motion_current[:, :-1]  # Approximate velocity
            
            # Solve contact-constrained dynamics
            pred_q_ddot = compute_contact_constrained_dynamics(
                pred_M_inv, pred_jactuation, pred_C, contact_mask, q_dot_current, constants.dt
            )
        else:
            # Fallback to basic physics without contact constraints
            pred_q_ddot = (pred_M_inv @ (pred_jactuation - pred_C).unsqueeze(2)).squeeze(2)

        return pred_q_ddot, contact_probs, contact_forces

    def forward(self, motion_input, gt_motion, mode, fusion=True):
        
        motion_feats = self.motion_fc_in(motion_input)
        motion_feats = self.arr0(motion_feats)
        motion_feats = self.motion_mlp(motion_feats)
        motion_feats = self.arr1(motion_feats)

        B, N, D = motion_feats.shape
        ## data-driven 
        motion_pred_data = torch.zeros([B, config.total_length, D]).float().to(motion_input.device)
        if self.data:
            motion_pred_data[:, :config.hist_length] = motion_input
            motion_pred_data[:, config.hist_length:] = self.motion_fc_out(motion_feats) + motion_pred_data[:, config.hist_length-1:config.hist_length]

        ## physics-driven and fusion
        pred_q_ddot_physics_gt = torch.zeros([B, config.total_length-2, D]).float().to(motion_input.device)
        motion_pred_physics_gt = torch.zeros([B, config.total_length, D]).float().to(motion_input.device)
        pred_q_ddot_physics_pred = torch.zeros([B, config.total_length-2, D]).float().to(motion_input.device)
        motion_pred_physics_pred = torch.zeros([B, config.total_length, D]).float().to(motion_input.device)

        motion_pred_fusion = torch.zeros([B, config.total_length, D]).float().to(motion_input.device)

        motion_feats_all = self.motion_feats_fc(motion_feats.reshape([B, N*D]))

        # fusion_weights = torch.tanh(self.fusion_net(motion_feats.reshape([B, N*D]))) ** 2

        motion_pred_physics_gt[:, :3] = motion_input[:, :3].clone()
        motion_pred_physics_pred[:, :config.hist_length] = motion_input[:, :config.hist_length].clone()
        motion_pred_fusion[:, :config.hist_length] = motion_input[:, :config.hist_length].clone()

        # Initialize contact tracking
        all_contact_probs = torch.zeros([B, config.total_length, 6]).float().to(motion_input.device)
        all_contact_forces = torch.zeros([B, config.total_length, 6, 3]).float().to(motion_input.device)
        
        for t in range(config.total_length-3):
            ## physics gt history
            if self.physics and mode=='train':
                pred_q_ddot_physics_gt[:, t+1], contact_probs_gt, contact_forces_gt = self.physics_forward(
                    motion_feats_all.clone(), gt_motion[:, t:t+3], B, D, vertices=None
                )
                motion_pred_physics_gt[:, t+3] = 2*gt_motion[:, t+2] - gt_motion[:, t+1] + pred_q_ddot_physics_gt[:, t+1].clone() * constants.dt**2                

            if t > config.hist_length-4:
                ## physics pred history
                if mode=='train' and not fusion:
                    pred_q_ddot_physics_pred = pred_q_ddot_physics_gt
                    motion_pred_physics_pred = motion_pred_physics_gt
                else:
                    pred_q_ddot_physics_pred[:, t+1], contact_probs_pred, contact_forces_pred = self.physics_forward(
                        motion_feats_all.clone(), motion_pred_physics_pred[:, t:t+3], B, D, vertices=None
                    )
                    motion_pred_physics_pred[:, t+3] = 2*motion_pred_physics_pred[:, t+2] - motion_pred_physics_pred[:, t+1] + pred_q_ddot_physics_pred[:, t+1].clone() * constants.dt**2
                    
                    # Store contact information
                    if contact_probs_pred is not None:
                        all_contact_probs[:, t+1] = contact_probs_pred
                    if contact_forces_pred is not None:
                        all_contact_forces[:, t+1] = contact_forces_pred
        ## fusion
        if fusion:
            time_idx = torch.arange(config.pred_length).float().to(motion_input.device).expand(B, -1) / config.pred_length
            weight_t = torch.tanh(self.fusion_net(motion_pred_data[:, config.hist_length:].clone().detach(), motion_pred_physics_pred[:, config.hist_length:].clone().detach(), motion_feats.clone().detach(), time_idx.clone().detach())) ** 2

            # NOVEL: Contact-Aware Adaptive Fusion
            # Compute velocities for energy analysis
            q_dot_data = compute_velocity_batch(motion_pred_data, constants.dt)
            q_dot_physics = compute_velocity_batch(motion_pred_physics_pred, constants.dt)
            
            # Get mass matrix for energy computation
            feature_t = torch.cat([motion_feats_all, torch.zeros(B, 3*D).to(motion_input.device)], dim=1)
            pred_M_vector = self.M_net_FC3(
                self.M_net_relu2(
                    self.M_net_FC2(
                        self.M_net_relu1(
                            self.M_net_FC1(feature_t)
                        )
                    )
                )
            )
            pred_M_inv = torch.zeros((B, D, D)).float().to(motion_input.device)
            tril_indices = torch.tril_indices(row=D, col=D, offset=0)
            pred_M_inv[:,tril_indices[0], tril_indices[1]] = pred_M_vector
            pred_M_inv[:,tril_indices[1], tril_indices[0]] = pred_M_vector
            
            # Compute energy-aware adaptive weights
            energy_adaptive_weights, energy_consistency = self.compute_energy_aware_fusion_weights(
                motion_pred_data, motion_pred_physics_pred, q_dot_data, q_dot_physics, pred_M_inv
            )
            
            # Compute contact-aware confidence
            contact_confidence = self.compute_contact_confidence(
                all_contact_probs[:, config.hist_length:], motion_pred_data[:, config.hist_length:], motion_pred_physics_pred[:, config.hist_length:]
            )
            
            # Combine learned weights with energy-aware and contact-aware weights
            combined_weights = (0.5 * weight_t + 
                              0.3 * energy_adaptive_weights[:, config.hist_length:] + 
                              0.2 * contact_confidence)

            for t in range(config.total_length-3):
                if t > config.hist_length-4:
                    pred_q_ddot_physics_pred_fusion, _, _ = self.physics_forward(motion_feats_all.clone(), motion_pred_fusion[:, t:t+3], B, D, vertices=None)
                    motion_pred_fusion_t = 2*motion_pred_fusion[:, t+2] - motion_pred_fusion[:, t+1] +\
                                            pred_q_ddot_physics_pred_fusion.clone() * constants.dt**2

                    # Use contact-aware adaptive fusion
                    motion_pred_fusion[:, t+3] = (1-combined_weights[:, t+3-config.hist_length]) * motion_pred_fusion_t + combined_weights[:, t+3-config.hist_length] * motion_pred_data[:, t+3]
        else:
            weight_t = torch.FloatTensor(1).fill_(0.).to(motion_input.device)
        return motion_pred_data, motion_pred_physics_gt, motion_pred_physics_pred, motion_pred_fusion, pred_q_ddot_physics_gt, weight_t

    def compute_energy(self, q, q_dot, M_inv, gravity=9.81):
        """
        Compute total energy (kinetic + potential) for energy conservation
        
        Args:
            q: joint positions [B, T, D] 
            q_dot: joint velocities [B, T-1, D]
            M_inv: inverse mass matrix [B, D, D]
            gravity: gravitational acceleration constant
            
        Returns:
            total_energy: total energy [B, T-1]
            kinetic_energy: kinetic energy [B, T-1] 
            potential_energy: potential energy [B, T-1]
        """
        B, T, D = q.shape
        
        # Compute kinetic energy: KE = 0.5 * q_dot^T * M * q_dot
        # Since we have M_inv, we need to compute M = (M_inv)^-1
        M = torch.inverse(M_inv + torch.eye(D).to(M_inv.device) * 1e-6)  # Add small regularization
        
        # Reshape for batch matrix multiplication
        q_dot_expanded = q_dot.unsqueeze(-1)  # [B, T-1, D, 1]
        M_expanded = M.unsqueeze(1).expand(-1, T-1, -1, -1)  # [B, T-1, D, D]
        
        # Compute kinetic energy: 0.5 * q_dot^T * M * q_dot
        kinetic_energy = 0.5 * torch.sum(q_dot_expanded.squeeze(-1) * torch.bmm(
            q_dot.view(-1, D).unsqueeze(1), M.view(-1, D, D)
        ).view(B, T-1, D), dim=-1)  # [B, T-1]
        
        # Compute potential energy: PE = m * g * height
        # For simplicity, use the root joint height (first 3 DOFs are root translation)
        root_height = q[:, :-1, 2]  # Z coordinate of root [B, T-1]
        
        # Estimate mass from diagonal of mass matrix (simplified)
        mass_estimate = torch.diagonal(M, dim1=-2, dim2=-1).mean(dim=-1)  # [B]
        mass_estimate = mass_estimate.unsqueeze(1).expand(-1, T-1)  # [B, T-1]
        
        potential_energy = mass_estimate * gravity * root_height  # [B, T-1]
        
        total_energy = kinetic_energy + potential_energy
        
        return total_energy, kinetic_energy, potential_energy

    def compute_energy_conservation_loss(self, q, q_dot, M_inv, dt=constants.dt):
        """
        Compute energy conservation loss
        
        Args:
            q: joint positions [B, T, D]
            q_dot: joint velocities [B, T-1, D] 
            M_inv: inverse mass matrix [B, D, D]
            dt: time step
            
        Returns:
            energy_loss: energy conservation loss scalar
        """
        total_energy, kinetic_energy, potential_energy = self.compute_energy(q, q_dot, M_inv)
        
        # Energy conservation: total energy should be approximately constant
        # Compute energy difference between consecutive time steps
        energy_diff = total_energy[:, 1:] - total_energy[:, :-1]  # [B, T-2]
        
        # Energy conservation loss: penalize changes in total energy
        energy_loss = torch.mean(energy_diff ** 2)
        
        return energy_loss

    def compute_energy_aware_fusion_weights(self, pred_data, pred_physics, q_dot_data, q_dot_physics, M_inv):
        """
        Novel Energy-Aware Adaptive Fusion: Use energy conservation as physics validity indicator
        
        Args:
            pred_data: data-driven predictions [B, T, D]
            pred_physics: physics-driven predictions [B, T, D] 
            q_dot_data: data-driven velocities [B, T-1, D]
            q_dot_physics: physics-driven velocities [B, T-1, D]
            M_inv: mass matrix [B, D, D]
            
        Returns:
            adaptive_weights: energy-aware fusion weights [B, T]
            energy_confidence: energy-based confidence scores [B, T]
        """
        B, T, D = pred_data.shape
        
        # Compute energy for both predictions
        _, _, _ = self.compute_energy(pred_data, q_dot_data, M_inv)
        total_energy_data, _, _ = self.compute_energy(pred_data, q_dot_data, M_inv)
        total_energy_physics, _, _ = self.compute_energy(pred_physics, q_dot_physics, M_inv)
        
        # Compute energy conservation violations
        energy_violation_data = torch.abs(total_energy_data[:, 1:] - total_energy_data[:, :-1])
        energy_violation_physics = torch.abs(total_energy_physics[:, 1:] - total_energy_physics[:, :-1])
        
        # Pad to match sequence length
        energy_violation_data = F.pad(energy_violation_data, (1, 0), value=0)
        energy_violation_physics = F.pad(energy_violation_physics, (1, 0), value=0)
        
        # Energy-based confidence: lower violation = higher confidence
        confidence_data = torch.exp(-energy_violation_data)
        confidence_physics = torch.exp(-energy_violation_physics)
        
        # Adaptive fusion weights based on energy conservation
        total_confidence = confidence_data + confidence_physics + 1e-8
        adaptive_weights = confidence_physics / total_confidence
        
        # Multi-scale energy analysis for temporal consistency
        energy_consistency = self.compute_multi_scale_energy_consistency(pred_data, pred_physics, q_dot_data, q_dot_physics, M_inv)
        
        return adaptive_weights, energy_consistency

    def compute_multi_scale_energy_consistency(self, pred_data, pred_physics, q_dot_data, q_dot_physics, M_inv):
        """
        Compute multi-scale energy consistency for temporal modeling
        
        Args:
            pred_data: data-driven predictions [B, T, D]
            pred_physics: physics-driven predictions [B, T, D]
            q_dot_data: data-driven velocities [B, T-1, D] 
            q_dot_physics: physics-driven velocities [B, T-1, D]
            M_inv: mass matrix [B, D, D]
            
        Returns:
            consistency_scores: multi-scale consistency scores [B, T]
        """
        B, T, D = pred_data.shape
        
        # Short-term energy consistency (3 frames)
        short_term_data = self.compute_energy_consistency_window(pred_data, q_dot_data, M_inv, window=3)
        short_term_physics = self.compute_energy_consistency_window(pred_physics, q_dot_physics, M_inv, window=3)
        
        # Medium-term energy consistency (10 frames) 
        medium_term_data = self.compute_energy_consistency_window(pred_data, q_dot_data, M_inv, window=10)
        medium_term_physics = self.compute_energy_consistency_window(pred_physics, q_dot_physics, M_inv, window=10)
        
        # Long-term energy consistency (entire sequence)
        long_term_data = self.compute_energy_consistency_window(pred_data, q_dot_data, M_inv, window=T)
        long_term_physics = self.compute_energy_consistency_window(pred_physics, q_dot_physics, M_inv, window=T)
        
        # Weighted combination of different scales
        consistency_scores = (0.5 * short_term_physics + 
                             0.3 * medium_term_physics + 
                             0.2 * long_term_physics)
        
        return consistency_scores

    def compute_energy_consistency_window(self, q, q_dot, M_inv, window):
        """
        Compute energy consistency within a sliding window
        
        Args:
            q: joint positions [B, T, D]
            q_dot: joint velocities [B, T-1, D]
            M_inv: mass matrix [B, D, D]
            window: window size
            
        Returns:
            consistency: energy consistency scores [B, T]
        """
        B, T, D = q.shape
        consistency = torch.zeros(B, T).to(q.device)
        
        for t in range(T):
            start_t = max(0, t - window + 1)
            end_t = min(T, t + 1)
            
            if end_t - start_t >= 2:
                q_window = q[:, start_t:end_t]
                q_dot_window = q_dot[:, start_t:end_t-1] if end_t > start_t + 1 else q_dot[:, start_t:start_t+1]
                
                total_energy, _, _ = self.compute_energy(q_window, q_dot_window, M_inv)
                
                if total_energy.shape[1] > 1:
                    energy_variance = torch.var(total_energy, dim=1)
                    consistency[:, t] = torch.exp(-energy_variance)
                else:
                    consistency[:, t] = 1.0
        
        return consistency

    def compute_contact_confidence(self, contact_probs, pred_data, pred_physics):
        """
        Compute contact-based confidence for adaptive fusion
        
        Args:
            contact_probs: Contact probabilities [B, T, num_contacts]
            pred_data: Data-driven predictions [B, T, D]
            pred_physics: Physics-driven predictions [B, T, D]
            
        Returns:
            contact_confidence: Contact-based confidence scores [B, T]
        """
        B, T, num_contacts = contact_probs.shape
        
        # Higher physics weight during contact (more constrained)
        # Higher data weight during non-contact (more freedom)
        contact_active = torch.any(contact_probs > 0.5, dim=-1)  # [B, T]
        
        # Contact confidence: favor physics when in contact, data when not
        contact_confidence = torch.where(
            contact_active,
            torch.ones_like(contact_active).float() * 0.8,  # High physics weight during contact
            torch.ones_like(contact_active).float() * 0.2   # Low physics weight during non-contact
        )
        
        return contact_confidence

class PhysMoP(nn.Module):
    def __init__(
            self,
            hist_length,
            physics=True, 
            data=True,
            fusion=False
    ):

        super(PhysMoP, self).__init__()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.hist_length = hist_length
        self.fusion=fusion

        self.regressor = Regression(physics, data)

    def forward_dynamics(self, gt_mesh, gt_q, gt_q_ddot, gt_M_inv, gt_JcT, device, mode='train'):
        # gt_mesh: NxTx6890x3
        # gt_q: NxTx63
        gt_q = gt_q.reshape([-1, config.total_length, 63])
        motion_pred_data, motion_pred_physics_gt, motion_pred_physics_pred, motion_pred_fusion, pred_q_ddot_physics_gt, weight_t = self.regressor(gt_q[:, :self.hist_length], gt_q, mode, self.fusion)
        _, pred_q_ddot_data, _ = smoothness_constraint(motion_pred_data.clone(), constants.dt)

        # Compute mass matrix for energy conservation
        B, T, D = motion_pred_fusion.shape
        motion_feats_all = self.regressor.motion_feats_fc(
            self.regressor.motion_fc_in(motion_pred_fusion[:, :self.hist_length]).reshape([B, self.hist_length*D])
        )
        
        # Get mass matrix from physics network
        feature_t = torch.cat([motion_feats_all, torch.zeros(B, 3*D).to(device)], dim=1)
        pred_M_vector = self.regressor.M_net_FC3(
            self.regressor.M_net_relu2(
                self.regressor.M_net_FC2(
                    self.regressor.M_net_relu1(
                        self.regressor.M_net_FC1(feature_t)
                    )
                )
            )
        )
        
        pred_M_inv = torch.zeros((B, D, D)).float().to(device)
        tril_indices = torch.tril_indices(row=D, col=D, offset=0)
        pred_M_inv[:,tril_indices[0], tril_indices[1]] = pred_M_vector
        pred_M_inv[:,tril_indices[1], tril_indices[0]] = pred_M_vector

        return (motion_pred_data, motion_pred_physics_gt, motion_pred_physics_pred, motion_pred_fusion, pred_q_ddot_data, pred_q_ddot_physics_gt, weight_t, pred_M_inv)
