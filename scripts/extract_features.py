import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm

def load_backbone(name='resnet50'):
    if name == 'resnet50':
        model = models.resnet50(weights='DEFAULT')
        model = torch.nn.Sequential(*list(model.children())[:-1])
    else:
        raise ValueError("Solo resnet50 soportado")
    model.eval()
    return model

def extract_features(image_path, model, transform):
    img = Image.open(image_path).convert('RGB')
    img_t = transform(img).unsqueeze(0)
    with torch.no_grad():
        feat = model(img_t).squeeze().numpy()
    return feat

def main():
    data_root = "data/csiro-biomass"
    features_dir = "features"
    os.makedirs(features_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    model = load_backbone('resnet50')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Leer el train.csv para obtener las rutas de imagen únicas
    train_csv = os.path.join(data_root, 'train.csv')
    df = pd.read_csv(train_csv)
    unique_images = df['image_path'].unique()
    print(f"Encontradas {len(unique_images)} imágenes únicas en train.")

    features = []
    for img_path in tqdm(unique_images, desc="Extrayendo características"):
        full_path = os.path.join(data_root, img_path)
        if not os.path.exists(full_path):
            features.append(np.zeros(2048))
            continue
        feat = extract_features(full_path, model, transform)
        features.append(feat)

    features_array = np.array(features)
    np.save(os.path.join(features_dir, 'train_features.npy'), features_array)
    print(f"Guardado features/train_features.npy con forma {features_array.shape}")

if __name__ == "__main__":
    main()