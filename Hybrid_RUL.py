import torch
import torch.nn as nn
import torch.optim as optim

class HybridRULPredictor(nn.Module):
    def __init__(self):
        super(HybridRULPredictor, self).__init__()

        # 1D Convolutional Layers
        self.conv1 = nn.Conv1d(in_channels=2, out_channels=18, kernel_size=2, stride=1, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv1d(in_channels=18, out_channels=36, kernel_size=2, stride=1, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2, padding=1)

        self.conv3 = nn.Conv1d(in_channels=36, out_channels=72, kernel_size=2, stride=1, padding=1)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2, padding=1)

        # Calculate the size after the convolutional layers
        self.conv_output_size = self.get_conv_output((2, 50))  # Adjust the input size as necessary
        self.fc1 = nn.Linear(self.conv_output_size, 420)  # Adjusted based on convolution and pooling output size
        self.dropout1 = nn.Dropout(0.1)

        # LSTM Layers
        self.lstm1 = nn.LSTM(input_size=420, hidden_size=32, batch_first=True, dropout=0.1)
        self.lstm2 = nn.LSTM(input_size=32, hidden_size=32, batch_first=True, dropout=0.1)

        # Fully Connected Layers after LSTM
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(0.1)

        self.fc3 = nn.Linear(16, 1)  # Final output layer for RUL

    def get_conv_output(self, input_size):
        # Create a dummy tensor with the given input size to pass through the conv layers
        dummy_input = torch.zeros(1, *input_size)
        dummy_output = self.conv1(dummy_input)
        dummy_output = self.pool1(dummy_output)
        dummy_output = self.conv2(dummy_output)
        dummy_output = self.pool2(dummy_output)
        dummy_output = self.conv3(dummy_output)
        dummy_output = self.pool3(dummy_output)
        return dummy_output.numel()  # Get the number of elements after the convolution layers

    def forward(self, x):
        # Permute input to shape (batch_size, channels, sequence_length)
        x = x.permute(0, 2, 1)  # Convert from (batch_size, sequence_length, 2) to (batch_size, 2, sequence_length)

        # 1D Convolutional Layers with ReLU and Max Pooling
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool3(x)

        # Flatten the output for fully connected layer
        x = x.view(x.size(0), -1)  # Flatten (batch_size, features)

        # Fully connected layer after convolutions
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout1(x)

        # Pass through the LSTM layers
        x, _ = self.lstm1(x.unsqueeze(1))  # Adding the sequence dimension for LSTM (batch, seq_len, input_size)
        x, _ = self.lstm2(x)

        # Pass through the fully connected layers after LSTM
        x = self.fc2(x[:, -1, :])  # Use the output of the last LSTM timestep
        x = self.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)  # Final output layer for RUL

        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Initialize model, loss function, and optimizer
model = HybridRULPredictor().to(device)
criterion = nn.MSELoss()  # Mean Squared Error Loss for regression tasks
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 10  # Adjust based on your requirements
for epoch in range(num_epochs):
    model.train()  # Set model to training mode
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Compute the loss
        loss = criterion(outputs, labels)

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        # Update running loss
        running_loss += loss.item()

        # Print the loss every 100 batches (optional)
        if batch_idx % 100 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    # Print the average loss after each epoch
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}")

# Save the trained model
torch.save(model.state_dict(), 'hybrid_rul_predictor.pth')
print("Model saved successfully!")

