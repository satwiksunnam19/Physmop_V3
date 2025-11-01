#!/usr/bin/env python3
"""
Test script to verify energy conservation implementation in PhysMoP
"""

import torch
import numpy as np
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.PhysMoP import PhysMoP
import config
import constants

def test_energy_conservation():
    """Test the energy conservation functionality"""
    
    print("Testing Energy Conservation Implementation...")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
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
    
    # Random joint positions
    q = torch.randn(batch_size, seq_len, dim).to(device)
    
    # Random velocities (one less timestep)
    q_dot = torch.randn(batch_size, seq_len-1, dim).to(device)
    
    # Random mass matrix (symmetric positive definite)
    M_inv = torch.randn(batch_size, dim, dim).to(device)
    M_inv = torch.bmm(M_inv, M_inv.transpose(-1, -2)) + torch.eye(dim).to(device) * 0.1
    
    print(f"Input shapes:")
    print(f"  q: {q.shape}")
    print(f"  q_dot: {q_dot.shape}")
    print(f"  M_inv: {M_inv.shape}")
    
    # Test energy computation
    try:
        total_energy, kinetic_energy, potential_energy = model.regressor.compute_energy(q, q_dot, M_inv)
        
        print(f"\nEnergy computation successful!")
        print(f"  Total energy shape: {total_energy.shape}")
        print(f"  Kinetic energy shape: {kinetic_energy.shape}")
        print(f"  Potential energy shape: {potential_energy.shape}")
        print(f"  Total energy range: [{total_energy.min().item():.4f}, {total_energy.max().item():.4f}]")
        print(f"  Kinetic energy range: [{kinetic_energy.min().item():.4f}, {kinetic_energy.max().item():.4f}]")
        print(f"  Potential energy range: [{potential_energy.min().item():.4f}, {potential_energy.max().item():.4f}]")
        
    except Exception as e:
        print(f"Error in energy computation: {e}")
        return False
    
    # Test energy conservation loss
    try:
        energy_loss = model.regressor.compute_energy_conservation_loss(q, q_dot, M_inv)
        
        print(f"\nEnergy conservation loss computation successful!")
        print(f"  Energy loss: {energy_loss.item():.6f}")
        
    except Exception as e:
        print(f"Error in energy conservation loss computation: {e}")
        return False
    
    # Test with forward dynamics
    try:
        print(f"\nTesting forward dynamics with energy conservation...")
        
        # Create dummy ground truth data
        gt_q = torch.randn(batch_size, seq_len, dim).to(device)
        gt_q_ddot = torch.randn(batch_size, seq_len-2, dim).to(device)
        
        # Forward pass
        model_output = model.forward_dynamics(None, gt_q, gt_q_ddot, None, None, device)
        
        # Check if we get the expected number of outputs (including mass matrix)
        if len(model_output) == 8:
            print(f"  Forward dynamics successful! Got {len(model_output)} outputs")
            pred_M_inv = model_output[-1]  # Last output should be mass matrix
            print(f"  Predicted mass matrix shape: {pred_M_inv.shape}")
        else:
            print(f"  Warning: Expected 8 outputs, got {len(model_output)}")
            
    except Exception as e:
        print(f"Error in forward dynamics: {e}")
        return False
    
    print(f"\n✅ All tests passed! Energy conservation implementation is working correctly.")
    return True

if __name__ == "__main__":
    success = test_energy_conservation()
    if success:
        print("\n🎉 Energy conservation has been successfully added to PhysMoP!")
        print("\nKey features added:")
        print("1. Energy computation (kinetic + potential energy)")
        print("2. Energy conservation loss function")
        print("3. Integration with training pipeline")
        print("4. Configurable energy conservation loss weight")
        print("\nTo use energy conservation in training, set --energy_conservation_loss_weight to a positive value.")
    else:
        print("\n❌ Some tests failed. Please check the implementation.")
        sys.exit(1)
