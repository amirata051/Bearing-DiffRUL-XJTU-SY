import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
import torch

class BearingDataset(Dataset):
    def __init__(self, data_dir, window_size=30, return_pairs=False):
        self.data_dir = data_dir
        self.window_size = window_size
        self.return_pairs = return_pairs
        self.data = []
        self.ruls = []
        self.ids = []

        for folder in ['35Hz12kN']:  
            path = os.path.join(data_dir, folder)
            for bearing in os.listdir(path):
                if bearing != 'Bearing1_1':  
                    continue
                bearing_path = os.path.join(path, bearing)
                files = sorted(os.listdir(bearing_path))
                bearing_data = []

                for file in files[:2]:
                    if file.endswith('.csv'):
                        signals = np.loadtxt(os.path.join(bearing_path, file), delimiter=',', skiprows=1, usecols=(0, 1), dtype=np.float32)
                        signals_min = signals.min(axis=0)
                        signals_max = signals.max(axis=0)
                        signals = (signals - signals_min) / (signals_max - signals_min)
                        bearing_data.append(signals)

                bearing_data = np.vstack(bearing_data)
                for i in range(0, len(bearing_data) - window_size + 1, 30):  
                    window = bearing_data[i:i + window_size]
                    self.data.append(window)
                    total_files = len(files)
                    total_time_seconds = total_files * 78
                    current_time_seconds = (i * 1.28 / window_size)
                    rul = max(0, total_time_seconds - current_time_seconds)
                    self.ruls.append(rul)
                    self.ids.append(f"{folder}_{bearing}_{file.split('.')[0]}")

        self.data = np.array(self.data)
        self.ruls = np.array(self.ruls)

        # Ensure the output/preprocessed directory exists
        preprocessed_dir = os.path.join('output', 'preprocessed')
        os.makedirs(preprocessed_dir, exist_ok=True)

        # Save preprocessed data to disk in the output/preprocessed subfolder
        np.save(os.path.join(preprocessed_dir, 'preprocessed_data_test.npy'), self.data)
        np.save(os.path.join(preprocessed_dir, 'preprocessed_ruls_test.npy'), self.ruls)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.data[idx])
        y = torch.FloatTensor([self.ruls[idx]])
        if self.return_pairs:
            pos_idx, neg_idx = self._get_pairs(idx)
            pos_x = torch.FloatTensor(self.data[pos_idx])
            neg_x = torch.FloatTensor(self.data[neg_idx])
            return x, pos_x, neg_x, y
        return x, y

    def _get_pairs(self, idx):
        rul = self.ruls[idx]
        similar_ruls = np.where(np.abs(self.ruls - rul) <= 5)[0]
        dissimilar_ruls = np.where((np.abs(self.ruls - rul) > 5) & (np.abs(self.ruls - rul) <= 15))[0]
        pos_idx = np.random.choice(similar_ruls) if len(similar_ruls) > 0 else idx
        neg_idx = np.random.choice(dissimilar_ruls) if len(dissimilar_ruls) > 0 else idx
        return pos_idx, neg_idx

class PreprocessedDataset(Dataset):
    def __init__(self, preprocessed_data_path, preprocessed_ruls_path, window_size=30, return_pairs=False):
        """
        Initialize the dataset with preprocessed vibration signals and RULs from XJTU-SY Bearing Datasets.

        Args:
            preprocessed_data_path (str): Path to preprocessed data file (e.g., preprocessed_data_test.npy).
            preprocessed_ruls_path (str): Path to preprocessed RULs file (e.g., preprocessed_ruls_test.npy).
            window_size (int): Size of the sliding window for time-series segmentation (default: 30).
            return_pairs (bool): Whether to return triplet samples (anchor, positive, negative) for contrastive learning.
        """
        # Load preprocessed data
        self.data = np.load(preprocessed_data_path)
        self.ruls = np.load(preprocessed_ruls_path)
        self.window_size = window_size
        self.return_pairs = return_pairs
        self.ids = [f"sample_{i}" for i in range(len(self.data))]  # Simple IDs for preprocessed data

    def __len__(self):
        # Return the total number of samples in the dataset
        return len(self.data)

    def __getitem__(self, idx):
        # Get a sample from the preprocessed dataset
        x = torch.FloatTensor(self.data[idx])  # Convert window to PyTorch tensor: [window_size, 2]
        y = torch.FloatTensor([self.ruls[idx]])  # Convert RUL to PyTorch tensor: [1]
        if self.return_pairs:
            # Select positive and negative samples based on RUL for contrastive learning
            pos_idx, neg_idx = self._get_pairs(idx)
            pos_x = torch.FloatTensor(self.data[pos_idx])
            neg_x = torch.FloatTensor(self.data[neg_idx])
            return x, pos_x, neg_x, y  # Return triplet data
        return x, y

    def _get_pairs(self, idx):
        # Select positive and negative samples based on RUL for triplet loss
        rul = self.ruls[idx]
        # Find samples with similar RUL (positive) and dissimilar RUL (negative)
        similar_ruls = np.where(np.abs(self.ruls - rul) <= 5)[0]  # δ1 = 5 for positive samples
        dissimilar_ruls = np.where((np.abs(self.ruls - rul) > 5) & (np.abs(self.ruls - rul) <= 15))[0]  # δ2 = 15 for negative samples
        pos_idx = np.random.choice(similar_ruls) if len(similar_ruls) > 0 else idx  # Random positive sample or self if none
        neg_idx = np.random.choice(dissimilar_ruls) if len(dissimilar_ruls) > 0 else idx  # Random negative sample or self if none
        return pos_idx, neg_idx

if __name__ == "__main__":
    data_dir = "/workspace/BearingGroup/XJTU_SY_benchmark/data/Data/XJTU-SY_Bearing_Datasets"
    dataset = BearingDataset(data_dir, window_size=30, return_pairs=True)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    for batch in dataloader:
        x, pos_x, neg_x, y = batch  
        print("Batch shape:", x.shape, pos_x.shape, neg_x.shape, y.shape)
        break