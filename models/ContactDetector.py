import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ContactDetector(nn.Module):
    """
    Contact Detection Module for Physics-Informed Motion Prediction
    
    Detects contact states (foot-ground, hand-object) from motion history
    and predicts contact forces for physics simulation.
    """
    
    def __init__(self, input_dim=63, vertex_dim=6890, num_contacts=6, hidden_dim=256):
        super(ContactDetector, self).__init__()
        
        self.num_contacts = num_contacts  # left/right heel, toe, palm
        self.input_dim = input_dim
        self.vertex_dim = vertex_dim
        self.hidden_dim = hidden_dim
        
        # Temporal CNN for motion features
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # Vertex-based contact features
        self.vertex_conv = nn.Sequential(
            nn.Conv1d(vertex_dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.ReLU()
        )
        
        # Contact probability prediction
        self.contact_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_contacts),
            nn.Sigmoid()
        )
        
        # Contact force prediction
        self.force_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_contacts, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_contacts * 3)  # 3D forces
        )
        
        # Contact-specific joint indices (SMPL joint indices)
        self.contact_joint_indices = {
            'left_heel': 7,    # Left ankle
            'right_heel': 8,   # Right ankle  
            'left_toe': 10,    # Left foot
            'right_toe': 11,   # Right foot
            'left_palm': 20,   # Left hand
            'right_palm': 21   # Right hand
        }
        
        # Contact-specific vertex regions (approximate SMPL vertex indices)
        self.contact_vertex_regions = {
            'left_heel': list(range(3000, 3200)),    # Left foot region
            'right_heel': list(range(3200, 3400)),   # Right foot region
            'left_toe': list(range(3400, 3600)),    # Left toe region
            'right_toe': list(range(3600, 3800)),   # Right toe region
            'left_palm': list(range(5000, 5200)),   # Left hand region
            'right_palm': list(range(5200, 5400))    # Right hand region
        }
        
    def forward(self, q, vertices=None):
        """
        Forward pass for contact detection
        
        Args:
            q: Joint positions [B, T, 63]
            vertices: Vertex positions [B, T, 6890, 3] (optional)
            
        Returns:
            contact_probs: Contact probabilities [B, T, num_contacts]
            contact_forces: Contact forces [B, T, num_contacts, 3]
        """
        B, T, D = q.shape
        
        # Extract temporal features from joint positions
        q_transposed = q.transpose(1, 2)  # [B, 63, T]
        temporal_feats = self.temporal_conv(q_transposed)  # [B, hidden_dim, T]
        temporal_feats = temporal_feats.transpose(1, 2)  # [B, T, hidden_dim]
        
        # Extract vertex-based features if available
        if vertices is not None:
            # Compute vertex-ground distances for contact regions
            vertex_feats = self.compute_vertex_contact_features(vertices)  # [B, T, hidden_dim]
        else:
            # Use joint-based approximation
            vertex_feats = self.compute_joint_contact_features(q)  # [B, T, hidden_dim]
        
        # Combine features
        combined_feats = torch.cat([temporal_feats, vertex_feats], dim=-1)  # [B, T, hidden_dim*2]
        
        # Predict contact probabilities
        contact_probs = self.contact_classifier(combined_feats)  # [B, T, num_contacts]
        
        # Predict contact forces
        force_input = torch.cat([combined_feats, contact_probs], dim=-1)  # [B, T, hidden_dim*2 + num_contacts]
        contact_forces_raw = self.force_predictor(force_input)  # [B, T, num_contacts*3]
        contact_forces = contact_forces_raw.view(B, T, self.num_contacts, 3)  # [B, T, num_contacts, 3]
        
        # Apply contact mask to forces (only non-zero forces when in contact)
        contact_mask = contact_probs.unsqueeze(-1)  # [B, T, num_contacts, 1]
        contact_forces = contact_forces * contact_mask
        
        return contact_probs, contact_forces
    
    def compute_vertex_contact_features(self, vertices):
        """
        Compute contact features from vertex positions
        
        Args:
            vertices: Vertex positions [B, T, 6890, 3]
            
        Returns:
            features: Contact features [B, T, hidden_dim]
        """
        B, T, V, _ = vertices.shape
        
        # Compute ground distances for each contact region
        contact_features = []
        
        for contact_name, vertex_indices in self.contact_vertex_regions.items():
            # Extract vertices for this contact region
            region_vertices = vertices[:, :, vertex_indices, :]  # [B, T, len(vertex_indices), 3]
            
            # Compute minimum distance to ground (z=0)
            ground_distances = region_vertices[:, :, :, 2]  # [B, T, len(vertex_indices)]
            min_distances = torch.min(ground_distances, dim=-1)[0]  # [B, T]
            
            # Compute contact probability based on distance
            contact_prob = torch.exp(-min_distances / 0.05)  # Soft contact probability
            
            contact_features.append(contact_prob)
        
        # Stack contact features
        contact_features = torch.stack(contact_features, dim=-1)  # [B, T, num_contacts]
        
        # Process through vertex conv
        contact_features_flat = contact_features.view(B * T, -1)  # [B*T, num_contacts]
        vertex_feats = self.vertex_conv(contact_features_flat.unsqueeze(-1))  # [B*T, hidden_dim, 1]
        vertex_feats = vertex_feats.squeeze(-1).view(B, T, -1)  # [B, T, hidden_dim]
        
        return vertex_feats
    
    def compute_joint_contact_features(self, q):
        """
        Compute contact features from joint positions (fallback when vertices unavailable)
        
        Args:
            q: Joint positions [B, T, 63]
            
        Returns:
            features: Contact features [B, T, hidden_dim]
        """
        B, T, D = q.shape
        
        # Extract joint positions for contact points
        contact_features = []
        
        for contact_name, joint_idx in self.contact_joint_indices.items():
            # Extract 3D position for this joint
            joint_pos = q[:, :, joint_idx*3:(joint_idx+1)*3]  # [B, T, 3]
            
            # Compute ground distance (z coordinate)
            ground_distance = joint_pos[:, :, 2]  # [B, T]
            
            # Compute contact probability
            contact_prob = torch.exp(-ground_distance / 0.1)
            
            contact_features.append(contact_prob)
        
        # Stack contact features
        contact_features = torch.stack(contact_features, dim=-1)  # [B, T, num_contacts]
        
        # Process through simple MLP
        contact_features_flat = contact_features.view(B * T, -1)  # [B*T, num_contacts]
        vertex_feats = F.linear(contact_features_flat, 
                              torch.randn(self.hidden_dim, self.num_contacts).to(q.device))  # [B*T, hidden_dim]
        vertex_feats = vertex_feats.view(B, T, -1)  # [B, T, hidden_dim]
        
        return vertex_feats
    
    def detect_contacts_geometric(self, vertices, threshold=0.02):
        """
        Generate geometric contact labels from vertex positions
        
        Args:
            vertices: Vertex positions [B, T, 6890, 3]
            threshold: Contact threshold distance
            
        Returns:
            contact_labels: Binary contact labels [B, T, num_contacts]
        """
        B, T, V, _ = vertices.shape
        contact_labels = torch.zeros(B, T, self.num_contacts).to(vertices.device)
        
        for i, (contact_name, vertex_indices) in enumerate(self.contact_vertex_regions.items()):
            # Extract vertices for this contact region
            region_vertices = vertices[:, :, vertex_indices, :]  # [B, T, len(vertex_indices), 3]
            
            # Compute minimum distance to ground
            ground_distances = region_vertices[:, :, :, 2]  # [B, T, len(vertex_indices)]
            min_distances = torch.min(ground_distances, dim=-1)[0]  # [B, T]
            
            # Binary contact labels
            contact_labels[:, :, i] = (min_distances < threshold).float()
        
        return contact_labels
    
    def compute_contact_consistency_loss(self, pred_contacts, gt_contacts):
        """
        Compute contact detection loss
        
        Args:
            pred_contacts: Predicted contact probabilities [B, T, num_contacts]
            gt_contacts: Ground truth contact labels [B, T, num_contacts]
            
        Returns:
            loss: Binary cross-entropy loss
        """
        return F.binary_cross_entropy(pred_contacts, gt_contacts)
    
    def compute_foot_skating_loss(self, vertices, contact_mask, threshold=0.02):
        """
        Compute foot skating loss (penalize foot motion during contact)
        
        Args:
            vertices: Vertex positions [B, T, 6890, 3]
            contact_mask: Contact mask [B, T, num_contacts]
            threshold: Contact threshold
            
        Returns:
            loss: Foot skating loss
        """
        B, T, V, _ = vertices.shape
        
        # Focus on foot contacts (first 4 contacts: left/right heel/toe)
        foot_contact_mask = contact_mask[:, :, :4]  # [B, T, 4]
        
        # Extract foot vertex regions
        foot_regions = []
        for i in range(4):  # 4 foot contacts
            contact_name = list(self.contact_vertex_regions.keys())[i]
            vertex_indices = self.contact_vertex_regions[contact_name]
            foot_regions.append(vertex_indices)
        
        skating_loss = 0.0
        
        for i, vertex_indices in enumerate(foot_regions):
            # Extract foot vertices
            foot_vertices = vertices[:, :, vertex_indices, :]  # [B, T, len(vertex_indices), 3]
            
            # Compute foot velocity (horizontal motion)
            foot_velocity = foot_vertices[:, 1:] - foot_vertices[:, :-1]  # [B, T-1, len(vertex_indices), 3]
            foot_velocity_horizontal = foot_velocity[:, :, :, :2]  # [B, T-1, len(vertex_indices), 2]
            
            # Compute horizontal velocity magnitude
            velocity_magnitude = torch.norm(foot_velocity_horizontal, dim=-1)  # [B, T-1, len(vertex_indices)]
            max_velocity = torch.max(velocity_magnitude, dim=-1)[0]  # [B, T-1]
            
            # Apply contact mask (penalize motion only when in contact)
            contact_mask_t = foot_contact_mask[:, :-1, i]  # [B, T-1]
            skating_loss += torch.mean(max_velocity * contact_mask_t)
        
        return skating_loss / 4.0  # Average over 4 foot contacts
