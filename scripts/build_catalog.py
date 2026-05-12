import pandas as pd
import os

def build_catalog(csv_path='data/csiro-biomass/train.csv', output_csv='data/catalog.csv'):
    df = pd.read_csv(csv_path)
    print(f"Filas originales: {len(df)}")
    print(f"Imágenes únicas (por image_path): {df['image_path'].nunique()}")
    
    # Pivot usando image_path como índice (cada imagen una fila)
    pivot = df.pivot(index='image_path', columns='target_name', values='target').reset_index()
    pivot.columns.name = None
    pivot.rename(columns={
        'Dry_Green_g': 'Dry_Green_g',
        'Dry_Dead_g': 'Dry_Dead_g',
        'Dry_Clover_g': 'Dry_Clover_g',
        'GDM_g': 'GDM_g',
        'Dry_Total_g': 'Dry_Total_g'
    }, inplace=True)
    
    # Tomar la primera ocurrencia de metadata para cada image_path
    metadata = df.groupby('image_path').first().reset_index()
    # Conservar las columnas que no cambian por target (State, Species, etc.)
    metadata = metadata[['image_path', 'sample_id', 'Sampling_Date', 'State', 'Species',
                         'Pre_GSHH_NDVI', 'Height_Ave_cm']]
    
    # Fusionar
    result = pd.merge(metadata, pivot, on='image_path', how='left')
    
    # Rellenar nulos con 0
    target_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    for col in target_cols:
        if col not in result.columns:
            result[col] = 0.0
    result.fillna(0, inplace=True)
    
    # Crear ID jerárquico (State.Species)
    result['hierarchical_id'] = result['State'].astype(str) + '.' + result['Species'].astype(str)
    unique_ids = result['hierarchical_id'].unique()
    silo_mapping = {id: idx for idx, id in enumerate(unique_ids)}
    result['silo_id'] = result['hierarchical_id'].map(silo_mapping)
    
    # Reordenar columnas
    cols = ['image_path', 'sample_id', 'Sampling_Date', 'State', 'Species',
            'Pre_GSHH_NDVI', 'Height_Ave_cm', 'hierarchical_id', 'silo_id'] + target_cols
    result = result[cols]
    
    # Guardar
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    result.to_csv(output_csv, index=False)
    print(f"✅ Catálogo guardado en {output_csv} con {len(result)} filas (deben ser {df['image_path'].nunique()}) y {len(unique_ids)} silos")
    return silo_mapping

if __name__ == "__main__":
    build_catalog()