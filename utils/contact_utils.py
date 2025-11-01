import torch
import torch.nn as nn
import numpy as np

def compute_contact_constrained_dynamics(M_inv, jactuation, C, contact_mask, q_dot_current, dt=0.04):
    """
    Solve contact-constrained dynamics
    
    Args:
        M_inv: Inverse mass matrix [B, D, D]
        jactuation: Joint actuation forces [B, D]
        C: Coriolis forces [B, D]
        contact_mask: Contact mask [B, num_contacts]
        q_dot_current: Current joint velocities [B, D]
        dt: Time step
        
    Returns:
        q_ddot: Constrained accelerations [B, D]
    """
    B, D = jactuation.shape
    
    # Basic dynamics: M * q_ddot = jactuation - C
    q_ddot_basic = torch.bmm(M_inv, (jactuation - C).unsqueeze(-1)).squeeze(-1)
    
    # Apply contact constraints
    q_ddot_constrained = q_ddot_basic.clone()
    
    # For contacts, enforce zero velocity constraint
    # This is a simplified constraint - in practice, you'd solve a constrained optimization problem
    
    # Map contact constraints to joint space
    # For simplicity, we'll assume foot contacts affect ankle joints
    contact_joint_indices = [7, 8, 10, 11]  # Left/right ankle, foot joints
    
    for i, joint_idx in enumerate(contact_joint_indices):
        if i < contact_mask.shape[1]:  # Check if contact exists
            contact_active = contact_mask[:, i] > 0.5  # [B]
            
            # Zero out acceleration for contacted joints
            q_ddot_constrained[contact_active, joint_idx*3:(joint_idx+1)*3] = 0.0
    
    return q_ddot_constrained

def compute_contact_forces_from_constraints(M_inv, jactuation, C, contact_mask, q_dot_current, dt=0.04):
    """
    Compute contact forces needed to satisfy contact constraints
    
    Args:
        M_inv: Inverse mass matrix [B, D, D]
        jactuation: Joint actuation forces [B, D]
        C: Coriolis forces [B, D]
        contact_mask: Contact mask [B, num_contacts]
        q_dot_current: Current joint velocities [B, D]
        dt: Time step
        
    Returns:
        contact_forces: Contact forces [B, num_contacts, 3]
    """
    B, D = jactuation.shape
    num_contacts = contact_mask.shape[1]
    
    # Initialize contact forces
    contact_forces = torch.zeros(B, num_contacts, 3).to(jactuation.device)
    
    # For each contact, compute required force to maintain constraint
    contact_joint_indices = [7, 8, 10, 11]  # Left/right ankle, foot joints
    
    for i, joint_idx in enumerate(contact_joint_indices):
        if i < num_contacts:
            contact_active = contact_mask[:, i] > 0.5  # [B]
            
            if contact_active.any():
                # Compute required force to counteract gravity and maintain contact
                # This is a simplified model - in practice, you'd solve the full constraint problem
                
                # Estimate required upward force (simplified)
                required_force = torch.zeros(B, 3).to(jactuation.device)
                required_force[:, 2] = 9.81  # Upward force to counteract gravity
                
                contact_forces[contact_active, i, :] = required_force[contact_active, :]
    
    return contact_forces

def compute_contact_consistency_loss(pred_contacts, gt_contacts):
    """
    Compute contact consistency loss
    
    Args:
        pred_contacts: Predicted contact probabilities [B, T, num_contacts]
        gt_contacts: Ground truth contact labels [B, T, num_contacts]
        
    Returns:
        loss: Contact consistency loss
    """
    # Binary cross-entropy loss
    bce_loss = nn.functional.binary_cross_entropy(pred_contacts, gt_contacts)
    
    # Temporal consistency loss (contacts should be smooth)
    temporal_loss = torch.mean(torch.abs(pred_contacts[:, 1:] - pred_contacts[:, :-1]))
    
    return bce_loss + 0.1 * temporal_loss

def compute_penetration_error(vertices, contact_mask, ground_level=0.0):
    """
    Compute penetration error (how much body penetrates ground)
    
    Args:
        vertices: Vertex positions [B, T, 6890, 3]
        contact_mask: Contact mask [B, T, num_contacts]
        ground_level: Ground level (z coordinate)
        
    Returns:
        penetration_error: Penetration error
    """
    B, T, V, _ = vertices.shape
    
    # Find vertices below ground level
    below_ground = vertices[:, :, :, 2] < ground_level  # [B, T, V]
    
    # Compute penetration depth
    penetration_depth = torch.clamp(ground_level - vertices[:, :, :, 2], min=0.0)  # [B, T, V]
    
    # Only consider penetration when in contact
    # For simplicity, we'll use foot contacts
    foot_contact_mask = contact_mask[:, :, :4]  # First 4 contacts are feet
    foot_contact_active = torch.any(foot_contact_mask > 0.5, dim=-1)  # [B, T]
    
    # Apply contact mask
    penetration_masked = penetration_depth * foot_contact_active.unsqueeze(-1).float()
    
    # Compute average penetration error
    penetration_error = torch.mean(penetration_masked)
    
    return penetration_error

def compute_contact_accuracy(pred_contacts, gt_contacts, threshold=0.5):
    """
    Compute contact detection accuracy
    
    Args:
        pred_contacts: Predicted contact probabilities [B, T, num_contacts]
        gt_contacts: Ground truth contact labels [B, T, num_contacts]
        threshold: Classification threshold
        
    Returns:
        accuracy: Contact detection accuracy
        precision: Precision
        recall: Recall
        f1: F1 score
    """
    # Convert probabilities to binary predictions
    pred_binary = (pred_contacts > threshold).float()
    
    # Compute metrics
    true_positives = torch.sum(pred_binary * gt_contacts)
    false_positives = torch.sum(pred_binary * (1 - gt_contacts))
    false_negatives = torch.sum((1 - pred_binary) * gt_contacts)
    true_negatives = torch.sum((1 - pred_binary) * (1 - gt_contacts))
    
    # Avoid division by zero
    precision = true_positives / (true_positives + false_positives + 1e-8)
    recall = true_positives / (true_positives + false_negatives + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    accuracy = (true_positives + true_negatives) / (true_positives + false_positives + false_negatives + true_negatives)
    
    return accuracy, precision, recall, f1

def visualize_contact_points(vertices, contact_probs, contact_threshold=0.5):
    """
    Visualize contact points for debugging
    
    Args:
        vertices: Vertex positions [B, T, 6890, 3]
        contact_probs: Contact probabilities [B, T, num_contacts]
        contact_threshold: Threshold for visualization
        
    Returns:
        contact_points: Contact point positions [B, T, num_contacts, 3]
    """
    B, T, V, _ = vertices.shape
    num_contacts = contact_probs.shape[2]
    
    # Contact-specific vertex regions
    contact_vertex_regions = {
        0: list(range(3000, 3200)),    # Left heel
        1: list(range(3200, 3400)),    # Right heel
        2: list(range(3400, 3600)),    # Left toe
        3: list(range(3600, 3800)),    # Right toe
        4: list(range(5000, 5200)),    # Left palm
        5: list(range(5200, 5400))     # Right palm
    }
    
    contact_points = torch.zeros(B, T, num_contacts, 3).to(vertices.device)
    
    for i in range(num_contacts):
        if i in contact_vertex_regions:
            vertex_indices = contact_vertex_regions[i]
            region_vertices = vertices[:, :, vertex_indices, :]  # [B, T, len(vertex_indices), 3]
            
            # Find closest vertex to ground
            ground_distances = region_vertices[:, :, :, 2]  # [B, T, len(vertex_indices)]
            min_indices = torch.argmin(ground_distances, dim=-1)  # [B, T]
            
            # Extract contact points
            for b in range(B):
                for t in range(T):
                    contact_points[b, t, i, :] = region_vertices[b, t, min_indices[b, t], :]
    
    return contact_points
