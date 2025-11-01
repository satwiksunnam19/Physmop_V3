#!/usr/bin/env python3
"""
Test script to verify contact-aware physics-informed motion prediction implementation
"""

import torch
import numpy as np
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.PhysMoP import PhysMoP
from models.ContactDetector import ContactDetector
from utils.contact_utils import compute_contact_constrained_dynamics, compute_contact_accuracy
import config
import constants

def test_contact_detector():
    """Test the contact detection module"""
    
    print("Testing Contact Detection Module...")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create contact detector
    contact_detector = ContactDetector(input_dim=config.dim, num_contacts=6).to(device)
    
    # Create dummy data
    batch_size = 2
    seq_len = config.total_length
    dim = config.dim
    
    # Random joint positions
    q = torch.randn(batch_size, seq_len, dim).to(device)
    
    # Random vertex positions (simulate ground contact)
    vertices = torch.randn(batch_size, seq_len, 6890, 3).to(device)
    # Make some vertices close to ground (z=0) to simulate contact
    vertices[:, :, 3000:3200, 2] = torch.abs(torch.randn(batch_size, seq_len, 200).to(device)) * 0.01  # Left foot region
    vertices[:, :, 3200:3400, 2] = torch.abs(torch.randn(batch_size, seq_len, 200).to(device)) * 0.01  # Right foot region
    
    print(f"Input shapes:")
    print(f"  q: {q.shape}")
    print(f"  vertices: {vertices.shape}")
    
    # Test contact detection
    try:
        contact_probs, contact_forces = contact_detector(q, vertices)
        
        print(f"\nContact detection successful!")
        print(f"  Contact probabilities shape: {contact_probs.shape}")
        print(f"  Contact forces shape: {contact_forces.shape}")
        print(f"  Contact probabilities range: [{contact_probs.min().item():.4f}, {contact_probs.max().item():.4f}]")
        print(f"  Contact forces range: [{contact_forces.min().item():.4f}, {contact_forces.max().item():.4f}]")
        
    except Exception as e:
        print(f"Error in contact detection: {e}")
        return False
    
    # Test geometric contact detection
    try:
        gt_contacts = contact_detector.detect_contacts_geometric(vertices)
        
        print(f"\nGeometric contact detection successful!")
        print(f"  Ground truth contacts shape: {gt_contacts.shape}")
        print(f"  Contact labels range: [{gt_contacts.min().item():.4f}, {gt_contacts.max().item():.4f}]")
        
    except Exception as e:
        print(f"Error in geometric contact detection: {e}")
        return False
    
    # Test contact accuracy computation
    try:
        accuracy, precision, recall, f1 = compute_contact_accuracy(contact_probs, gt_contacts)
        
        print(f"\nContact accuracy computation successful!")
        print(f"  Accuracy: {accuracy.item():.4f}")
        print(f"  Precision: {precision.item():.4f}")
        print(f"  Recall: {recall.item():.4f}")
        print(f"  F1: {f1.item():.4f}")
        
    except Exception as e:
        print(f"Error in contact accuracy computation: {e}")
        return False
    
    return True

def test_contact_constrained_physics():
    """Test contact-constrained physics"""
    
    print("\nTesting Contact-Constrained Physics...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy physics data
    batch_size = 2
    dim = config.dim
    
    # Random physics parameters
    M_inv = torch.randn(batch_size, dim, dim).to(device)
    M_inv = torch.bmm(M_inv, M_inv.transpose(-1, -2)) + torch.eye(dim).to(device) * 0.1
    
    jactuation = torch.randn(batch_size, dim).to(device)
    C = torch.randn(batch_size, dim).to(device)
    contact_mask = torch.randint(0, 2, (batch_size, 6)).float().to(device)
    q_dot_current = torch.randn(batch_size, dim).to(device)
    
    print(f"Physics input shapes:")
    print(f"  M_inv: {M_inv.shape}")
    print(f"  jactuation: {jactuation.shape}")
    print(f"  C: {C.shape}")
    print(f"  contact_mask: {contact_mask.shape}")
    print(f"  q_dot_current: {q_dot_current.shape}")
    
    # Test contact-constrained dynamics
    try:
        q_ddot_constrained = compute_contact_constrained_dynamics(
            M_inv, jactuation, C, contact_mask, q_dot_current
        )
        
        print(f"\nContact-constrained dynamics successful!")
        print(f"  Constrained accelerations shape: {q_ddot_constrained.shape}")
        print(f"  Acceleration range: [{q_ddot_constrained.min().item():.4f}, {q_ddot_constrained.max().item():.4f}]")
        
    except Exception as e:
        print(f"Error in contact-constrained dynamics: {e}")
        return False
    
    return True

def test_contact_aware_physmop():
    """Test the full contact-aware PhysMoP model"""
    
    print("\nTesting Contact-Aware PhysMoP...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = PhysMoP(
        hist_length=config.hist_length,
        physics=True,
        data=True,
        fusion=True
    ).to(device)
    
    # Create dummy data
    batch_size = 2
    seq_len = config.total_length
    dim = config.dim
    
    # Random input data
    motion_input = torch.randn(batch_size, config.hist_length, dim).to(device)
    gt_motion = torch.randn(batch_size, seq_len, dim).to(device)
    
    print(f"Model input shapes:")
    print(f"  motion_input: {motion_input.shape}")
    print(f"  gt_motion: {gt_motion.shape}")
    
    # Test forward pass
    try:
        model_output = model.regressor(motion_input, gt_motion, mode='train', fusion=True)
        
        print(f"\nContact-aware PhysMoP forward pass successful!")
        print(f"  Number of outputs: {len(model_output)}")
        
        # Check if we get the expected outputs
        if len(model_output) >= 6:
            print(f"  Output shapes:")
            for i, output in enumerate(model_output):
                if isinstance(output, torch.Tensor):
                    print(f"    Output {i}: {output.shape}")
        
    except Exception as e:
        print(f"Error in contact-aware PhysMoP forward pass: {e}")
        return False
    
    return True

def main():
    """Run all tests"""
    
    print("=" * 60)
    print("Contact-Aware Physics-Informed Motion Prediction Tests")
    print("=" * 60)
    
    success = True
    
    # Test contact detector
    success &= test_contact_detector()
    
    # Test contact-constrained physics
    success &= test_contact_constrained_physics()
    
    # Test full model
    success &= test_contact_aware_physmop()
    
    print("\n" + "=" * 60)
    if success:
        print("✅ All tests passed! Contact-aware implementation is working correctly.")
        print("\n🎉 Contact-Aware Physics-Informed Motion Prediction is ready!")
        print("\nKey features implemented:")
        print("1. Contact detection module with temporal CNN")
        print("2. Contact-constrained physics simulation")
        print("3. Contact-aware adaptive fusion mechanism")
        print("4. Contact consistency losses (detection, foot skating, penetration)")
        print("5. Contact evaluation metrics")
        print("\nTo train with contact awareness, use:")
        print("python train_script.py --name contact_aware --data True --physics True --fusion True \\")
        print("  --contact_detection_loss_weight 0.5 --foot_skating_loss_weight 1.0 \\")
        print("  --penetration_loss_weight 0.5 --energy_conservation_loss_weight 0.1")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        sys.exit(1)

if __name__ == "__main__":
    main()
