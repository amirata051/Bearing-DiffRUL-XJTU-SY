# config.py
config = {
    "input_size": 2,  # Number of features (horizontal and vertical vibration signals) for XJTU-SY dataset
    "hidden_size": 64,  # Size of hidden layers
    "latent_dim": 2,  # Dimension of latent variable
    "window_size": 30,  # Size of the time window
    "num_layers": 2,  # Number of LSTM layers
    "bidirectional": True,  # Use bidirectional LSTM
    "dropout_lstm_encoder": 0.1,  # Dropout rate for Encoder LSTM
    "dropout_lstm_decoder": 0.1,  # Dropout rate for Decoder LSTM
    "dropout_layer_encoder": 0.1,  # Dropout rate for Encoder layers
    "dropout_layer_decoder": 0.1,  # Dropout rate for Decoder layers
    "regression_dims": 64,  # Dimension of regression layer for RUL prediction
    "dropout_regressor": 0.1,  # Dropout rate for the regressor in TSHAE
    "reconstruct": True,  # Enable reconstruction mode in TSHAE
    "lr": 0.001,  # Learning rate
    "max_epochs": 50,  # Number of epochs for training
    "batch_size": 32,  # Batch size for training
    "output_dir": "./output",  # Output directory for saving models and data
    "vae_model_path": "./output/best_vae_model.pt",  # Path to the saved DTE model
    "noise_steps": 1000,  # Number of noise steps for Diffusion
    "beta_start": 0.0001,  # Starting value of beta for Diffusion
    "beta_end": 0.02,  # Ending value of beta for Diffusion
    "schedule_name": "linear",  # Type of beta scheduling (linear)
    "residual_channels": 64,  # Number of residual channels for DiffWave
    "residual_layers": 30,  # Number of residual layers
    "dilation_cycle_length": 10,  # Dilation cycle length for DiffWave
    "KLLoss_weight": 1,  # Weight for KL loss in DTE
    "RegLoss_weight": 1,  # Weight for regression loss in DTE
    "ReconLoss_weight": 1,  # Weight for reconstruction loss in DTE
    "TripletLoss_weight": 10,  # Weight for triplet loss in DTE
    "TripletLoss_margin": 0.4,  # Margin for triplet loss in DTE
    "TripletLoss_p": 2  # Parameter p for triplet loss
}