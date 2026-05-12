import torch
import numpy as np
import sys
sys.path.append('.')
from shared_expert.model import SharedExpertMoE

def monitor_silo(model, silo_id, sample_feature):
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(sample_feature).unsqueeze(0), torch.tensor([silo_id]))
    return pred.numpy().squeeze()

# Ejemplo de uso (cargar modelo, etc.)
if __name__ == "__main__":
    # Cargar modelo
    model = SharedExpertMoE(input_dim=2048, hidden_dim=512, output_dim=5)
    # ... agregar cabezas, cargar pesos, etc.
    # Luego monitorear
    # pred = monitor_silo(model, silo_id, feature_vector)