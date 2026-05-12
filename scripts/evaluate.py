import torch
import numpy as np
import pandas as pd
import sys
sys.path.append('.')
from shared_expert.model import SharedExpertMoE

def evaluate(model_path='models_shared/csiro_model.pth',
             features_path='features/test_features.npy',
             catalog_path='data/catalog.csv',
             batch_size=64):
    X = np.load(features_path)
    df = pd.read_csv(catalog_path)
    target_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'Dry_Chlorophyll_g', 'Dry_Total_g']  # ajusta si difiere
    y = df[target_cols].values
    silo_ids = df['silo_id'].values

    num_silos = df['silo_id'].max() + 1
    model = SharedExpertMoE(input_dim=2048, hidden_dim=512, output_dim=5)
    for _ in range(num_silos):
        model.add_head()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    silo_ids_t = torch.tensor(silo_ids, dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(X_t, y_t, silo_ids_t)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)

    loss_fn = torch.nn.MSELoss()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch_X, batch_y, batch_ids in dataloader:
            pred = model(batch_X, batch_ids)
            loss = loss_fn(pred, batch_y)
            total_loss += loss.item() * batch_X.size(0)
            total_samples += batch_X.size(0)
    avg_loss = total_loss / total_samples
    print(f"📊 MSE en test: {avg_loss:.6f}")

if __name__ == "__main__":
    evaluate()