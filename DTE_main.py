"""
DTE train
"""

import os
import json
import pickle
import torch
import logging
import argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from utils import utils
from utils.loss import TotalLoss
from DTE_model.DTE_network import Encoder, Decoder, TSHAE
from DTE_running import train_epoch, valid_epoch, get_dataset_score

from config import config
from dataset import PreprocessedDataset
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def model_train(config, train_loader, valid_loader):
    # model initialization
    encoder = Encoder(config)
    decoder = Decoder(config)
    model = TSHAE(config, encoder, decoder)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    criterion = TotalLoss(config)

    # start training
    best_epoch = 0
    best_rmse = float('inf')
    history = defaultdict(list)
    for epoch in tqdm(range(config['max_epochs']), desc="Training"):
        # train
        train_epoch(config, epoch, model, optimizer, criterion, train_loader, history)
        # valid
        valid_epoch(config, epoch, model, criterion, valid_loader, history)
        # get valid score
        valid_score, valid_rmse = get_dataset_score(config, model, valid_loader, history)

        # save the epoch with the best validation loss
        if valid_rmse < best_rmse:
            best_epoch = epoch
            best_rmse = valid_rmse
            torch.save(model, os.path.join(config['output_dir'], 'best_vae_model.pt'))

        for key in history:
            logging.info(f"Epoch: {epoch}/{config['max_epochs']}, {key}: {history[key][-1] :.4f}")
            print(f"Epoch: {epoch}/{config['max_epochs']}, {key}: {history[key][-1] :.4f}")

        logging.info("Epoch: {}/{}, Valid Score: {:.4f}, Valid Rmse: {:.4f}, Beat Valid Rmse: {:.4f}"
                     .format(epoch, config['max_epochs'], valid_score, valid_rmse, best_rmse))
        print("Epoch: {}/{}, Valid Score: {:.4f}, Valid Rmse: {:.4f}, Beat Valid Rmse: {:.4f}"
              .format(epoch, config['max_epochs'], valid_score, valid_rmse, best_rmse))

        if (epoch + 1) % 5 == 0:
            torch.save(model, os.path.join(config['output_dir'], 'vae_model_epoch_{}.pt'.format(epoch+1)))

    torch.save(model, os.path.join(config['output_dir'], 'final_vae_model.pt'))

if __name__ == "__main__":

    # Load preprocessed data paths
    preprocessed_data_path = "output/preprocessed/preprocessed_data_test.npy"
    preprocessed_ruls_path = "output/preprocessed/preprocessed_ruls_test.npy"

    # Load preprocessed data (optional, for splitting or direct use)
    data = np.load(preprocessed_data_path)
    ruls = np.load(preprocessed_ruls_path)

    # Split data into train and validation sets
    train_data, valid_data, train_ruls, valid_ruls = train_test_split(data, ruls, test_size=0.2, random_state=42)

    # Create datasets and data loaders using PreprocessedDataset
    train_dataset = PreprocessedDataset(preprocessed_data_path, preprocessed_ruls_path, window_size=config['window_size'], return_pairs=True)
    valid_dataset = PreprocessedDataset(preprocessed_data_path, preprocessed_ruls_path, window_size=config['window_size'], return_pairs=False)

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config['batch_size'], shuffle=False)

    # Train the model
    model_train(config, train_loader, valid_loader)