import torch
from torch import nn
from torchdiffeq import odeint
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd
import os
from HW5 import *

if __name__ == "__main__":

    
    model = torch.load("ODE/NNODE_weights.pth", map_location="cpu")  # or remove map_location if on GPU
    model.eval()    
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
    lossfn = nn.MSELoss()



    loss_test = train(y_test, t_test, model, optimizer, lossfn)
    print(f"Test Losses:  {loss_test}")
    loss_total = train(y_test, t_test, model, optimizer, lossfn)
    print(f"Total Losses:{loss_total}")
