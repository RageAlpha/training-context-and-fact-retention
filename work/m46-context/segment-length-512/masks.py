"""Construct one layer's causal mask in the 2 x 2 boundary/window experiment."""
import torch

def allowed(window,cut,device="cpu"):
    positions=torch.arange(512,device=device)
    distance=positions[:,None]-positions[None,:]
    mask=(distance>=0)&(distance<window)
    if cut:
        half=positions//256
        mask=mask & (half[:,None]==half[None,:])
    return mask
