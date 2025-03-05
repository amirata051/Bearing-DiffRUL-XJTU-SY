import torch
import torch.nn as nn
import torch.optim as optim


class RNNRULPredictor(nn.Module):
    def __init__(self):
        super(RNNRULPredictor, self).__init__()

        # First LSTM layer
        self.lstm1 = nn.LSTM(input_size=2, hidden_size=64, batch_first=True, dropout=0.1)

        # Second LSTM layer
        self.lstm2 = nn.LSTM(input_size=64, hidden_size=64, batch_first=True, dropout=0.1)

        # Fully connected layers
        self.fc1 = nn.Linear(64, 16)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.1)

        self.fc2 = nn.Linear(16, 8)
        self.dropout2 = nn.Dropout(0.1)

        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        # First LSTM layer
        x, _ = self.lstm1(x)

        # Second LSTM layer
        x, _ = self.lstm2(x)

        # Use the last time step output for regression (many-to-one)
        x = x[:, -1, :]  # Get the last hidden state

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)  # Final output

        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Initialize model, loss function, and optimizer
model = RNNRULPredictor().to(device)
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
torch.save(model.state_dict(), 'rnn_rul_predictor.pth')
print("Model saved successfully!")
