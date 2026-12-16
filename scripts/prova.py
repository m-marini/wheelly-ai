import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(1, 10, device=device)
layer = nn.Linear(10, 4).to(device)

print("Dispositivo in uso:", device)
print("Output rete:", layer(x))
