import torch
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import sys
sys.path.append('.')
from shared_expert.model import SharedExpertMoE

def train_csiro(features_path='features/train_features.npy',
                catalog_path='data/catalog.csv',
                epochs=50,
                lr=0.001,
                batch_size=32):
    # Cargar características
    X = np.load(features_path)  # (357, 2048)
    print(f"Características cargadas: {X.shape}")

    # Cargar catálogo
    df = pd.read_csv(catalog_path)
    target_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    y = df[target_cols].values
    silo_ids = df['silo_id'].values
    num_silos = df['silo_id'].max() + 1

    print(f"Muestras: {X.shape[0]},   Silos únicos: {num_silos}")

    # Alinear tamaños (deberían ser iguales)
    if X.shape[0] != y.shape[0]:
        print(f"Error: características ({X.shape[0]}) vs catálogo ({y.shape[0]})")
        return

    # Normalizar etiquetas (valores grandes pueden causar nan)
    y_max = y.max(axis=0)
    y_norm = y / (y_max + 1e-8)
    print(f"Factor de normalización y_max: {y_max}")

    # Modelo
    model = SharedExpertMoE(input_dim=2048, hidden_dim=512, output_dim=5)
    for _ in range(num_silos):
        model.add_head()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    # Tensores
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y_norm, dtype=torch.float32)
    silo_ids_t = torch.tensor(silo_ids, dtype=torch.long)

    n_samples = X_t.shape[0]
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        indices = np.random.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_idx = indices[start:end]
            X_batch = X_t[batch_idx]
            y_batch = y_t[batch_idx]
            silo_batch = silo_ids_t[batch_idx]

            optimizer.zero_grad()
            pred = model(X_batch, silo_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch_idx)

        avg_loss = total_loss / n_samples
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss: {avg_loss:.6f}")

    # Guardar
    os.makedirs('models_shared', exist_ok=True)
    torch.save(model.state_dict(), 'models_shared/csiro_model.pth')
    np.save('models_shared/y_max.npy', y_max)
    print("✅ Modelo guardado en models_shared/csiro_model.pth")

if __name__ == "__main__":
    train_csiro()