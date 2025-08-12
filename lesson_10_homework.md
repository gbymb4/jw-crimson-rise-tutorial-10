# PyTorch Fundamentals Homework - Step by Step Practice

## Instructions
Complete each exercise in order. The goal is to build muscle memory for the core PyTorch workflow. Type out each solution from scratch (don't copy-paste) to reinforce the patterns.

---

## Exercise 1: Data Loading and Preprocessing (Repeat 3 times with different datasets)

### 1A: Digits Dataset
```python
# Complete this code - fill in the blanks
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Step 1: Load the digits dataset
digits = ____________________
X = ____________________  # Feature data
y = ____________________  # Target labels

print(f"Data shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"Number of classes: {len(np.unique(y))}")
```

### 1B: Wine Dataset
```python
# Now do the same with wine dataset
from sklearn.datasets import load_wine

# Step 1: Load the wine dataset
wine = ____________________
X = ____________________
y = ____________________

print(f"Data shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"Number of classes: {len(np.unique(y))}")
```

### 1C: Breast Cancer Dataset
```python
# One more time with breast cancer dataset
from sklearn.datasets import load_breast_cancer

# Step 1: Load the breast cancer dataset
cancer = ____________________
X = ____________________
y = ____________________

print(f"Data shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"Number of classes: {len(np.unique(y))}")
```

---

## Exercise 2: Train-Test Split (Practice the pattern 3 times)

### 2A: Basic Split
```python
# Using the digits dataset from 1A, complete the split
X_train, X_test, y_train, y_test = train_test_split(
    ____, ____, 
    test_size=____, 
    random_state=____
)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")
```

### 2B: Split with Stratification
```python
# Same split but with stratification to maintain class balance
X_train, X_test, y_train, y_test = train_test_split(
    ____, ____, 
    test_size=____, 
    random_state=____,
    stratify=____
)

print(f"Training labels distribution: {np.bincount(y_train)}")
print(f"Test labels distribution: {np.bincount(y_test)}")
```

### 2C: Split with Scaling
```python
# Split AND scale the data
X_train, X_test, y_train, y_test = train_test_split(
    ____, ____, 
    test_size=0.2, 
    random_state=42
)

# Scale the features
scaler = ____________________
X_train_scaled = scaler.____________________
X_test_scaled = scaler.____________________

print(f"Original X_train mean: {X_train.mean():.4f}")
print(f"Scaled X_train mean: {X_train_scaled.mean():.4f}")
```

---

## Exercise 3: Converting to PyTorch Tensors (Memorize this pattern!)

### 3A: Basic Tensor Conversion
```python
# Convert numpy arrays to PyTorch tensors
# Fill in the correct dtype for each

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.____)
y_train_tensor = torch.tensor(y_train, dtype=torch.____)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.____)
y_test_tensor = torch.tensor(y_test, dtype=torch.____)

print(f"X_train_tensor shape: {X_train_tensor.shape}")
print(f"X_train_tensor dtype: {X_train_tensor.dtype}")
print(f"y_train_tensor dtype: {y_train_tensor.dtype}")
```

### 3B: Tensor Conversion with Device
```python
# Convert to tensors and move to device (GPU if available)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.____).to(____)
y_train_tensor = torch.tensor(y_train, dtype=torch.____).to(____)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.____).to(____)
y_test_tensor = torch.tensor(y_test, dtype=torch.____).to(____)

print(f"Device being used: {device}")
print(f"X_train_tensor device: {X_train_tensor.device}")
```

### 3C: Alternative Tensor Creation
```python
# Practice alternative ways to create tensors
X_train_tensor = torch.from_numpy(X_train_scaled).____(____)
y_train_tensor = torch.from_numpy(y_train).____(____)
X_test_tensor = torch.from_numpy(X_test_scaled).____(____)
y_test_tensor = torch.from_numpy(y_test).____(____)

print("Tensors created using torch.from_numpy()")
```

---

## Exercise 4: Define Neural Network Models (Practice the class structure)

### 4A: Simple 2-Layer Network
```python
class SimpleNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleNet, self).____()
        self.fc1 = nn.Linear(____, 128)
        self.fc2 = nn.Linear(____, ____)
        
    def forward(self, x):
        x = torch.relu(self.____(x))
        x = self.____(x)
        return x

# Create the model
input_dim = ____  # Number of features
output_dim = ____  # Number of classes
model = SimpleNet(____, ____)

print(f"Model: {model}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
```

### 4B: 3-Layer Network with Dropout
```python
class DeepNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.____(____, ____)
        self.dropout1 = nn.____(____)
        self.fc2 = nn.____(____, ____)
        self.dropout2 = nn.____(____)
        self.fc3 = nn.____(____, ____)
        
    def forward(self, x):
        x = torch.____(____(x)))
        x = self.____(x)
        x = torch.____(____(x)))
        x = self.____(x)
        x = self.____(x)
        return x

model = DeepNet(input_dim=____, hidden_dim=64, output_dim=____)
```

### 4C: Network with Batch Normalization
```python
class BatchNormNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.____(____, 128)
        self.bn1 = nn.____(____)
        self.fc2 = nn.____(____, 64)
        self.bn2 = nn.____(____)
        self.fc3 = nn.____(____, ____)
        
    def forward(self, x):
        x = torch.____(____(____(____(x))))
        x = torch.____(____(____(____(x))))
        x = self.____(x)
        return x

model = BatchNormNet(____, ____)
```

---

## Exercise 5: Loss Functions and Optimizers (Memorize these combinations)

### 5A: Classification Setup
```python
# For multi-class classification
criterion = nn.____()  # What loss function for multi-class?
optimizer = optim.____(____.parameters(), lr=____)  # Popular optimizer

print(f"Loss function: {criterion}")
print(f"Optimizer: {optimizer}")
```

### 5B: Different Optimizers
```python
# Try different optimizers with the same model
optimizer_sgd = optim.____(____.parameters(), lr=0.01)
optimizer_adam = optim.____(____.parameters(), lr=____)
optimizer_rmsprop = optim.____(____.parameters(), lr=____)

# Which would you choose for this problem and why?
# Write your answer as a comment:
# My choice: ______ because ___________
```

### 5C: Binary Classification Setup
```python
# If this were binary classification, what would change?
criterion_binary = nn.____()  # Different loss for binary
model_binary = SimpleNet(input_dim, ____)  # Different output dim
optimizer_binary = optim.____(____.parameters(), lr=0.001)
```

---

## Exercise 6: Training Loop (This is the most important to memorize!)

### 6A: Basic Training Loop
```python
num_epochs = 10
loss_history = []

for epoch in range(num_epochs):
    model.____()  # Set model to training mode
    
    # Forward pass
    outputs = model(____)
    loss = criterion(____, ____)
    
    # Backward pass
    ____.zero_grad()  # Clear gradients
    loss.____()       # Compute gradients
    ____.step()       # Update weights
    
    loss_history.append(loss.item())
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
```

### 6B: Training Loop with Batching
```python
from torch.utils.data import DataLoader, TensorDataset

# Create dataset and dataloader
dataset = TensorDataset(____, ____)
dataloader = DataLoader(dataset, batch_size=32, shuffle=____)

model.train()
for epoch in range(num_epochs):
    total_loss = 0
    for batch_X, batch_y in ____:
        # Forward pass
        outputs = model(____)
        loss = criterion(____, ____)
        
        # Backward pass  
        ____.zero_grad()
        loss.backward()
        ____.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(____)
    loss_history.append(avg_loss)
    print(f"Epoch [{epoch+1}/{num_epochs}], Avg Loss: {avg_loss:.4f}")
```

### 6C: Complete Training with Validation
```python
# Split training data into train/validation
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_tensor, y_train_tensor, test_size=0.2, random_state=42
)

train_dataset = TensorDataset(____, ____)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

val_dataset = TensorDataset(____, ____)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

train_losses = []
val_losses = []

for epoch in range(num_epochs):
    # Training phase
    model.____()
    train_loss = 0
    for batch_X, batch_y in train_loader:
        outputs = ____(____)
        loss = ____(____, ____)
        
        ____.zero_grad()
        ____.backward()
        ____.step()
        
        train_loss += ____.item()
    
    # Validation phase
    model.____()  # Set to evaluation mode
    val_loss = 0
    with torch.____():  # Disable gradient computation
        for batch_X, batch_y in val_loader:
            outputs = ____(____)
            loss = ____(____, ____)
            val_loss += ____.item()
    
    train_losses.append(train_loss / len(train_loader))
    val_losses.append(val_loss / len(val_loader))
    
    print(f"Epoch {epoch+1}: Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}")
```

---

## Exercise 7: Model Evaluation (Practice different metrics)

### 7A: Basic Accuracy
```python
model.____()  # Set to evaluation mode
with torch.no_grad():
    outputs = model(____)
    _, predicted = torch.____(____, dim=1)  # Get class predictions
    accuracy = (predicted == ____).float().mean()
    
print(f"Test Accuracy: {accuracy.item() * 100:.2f}%")
```

### 7B: Detailed Evaluation
```python
from sklearn.metrics import classification_report, confusion_matrix

model.eval()
with torch.no_grad():
    outputs = model(X_test_tensor)
    _, predicted = torch.max(outputs, 1)
    
    # Convert back to numpy for sklearn metrics
    y_true = ____.cpu().numpy()
    y_pred = ____.cpu().numpy()
    
    accuracy = (y_pred == y_true).mean()
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
```

### 7C: Probability Predictions
```python
model.eval()
with torch.no_grad():
    logits = model(X_test_tensor)
    probabilities = torch.____(____, dim=1)  # Convert logits to probabilities
    confidence, predicted = torch.____(____, dim=1)
    
    # Show predictions with confidence
    for i in range(5):  # First 5 predictions
        true_label = y_test_tensor[i].item()
        pred_label = predicted[i].item()
        conf = confidence[i].item()
        
        print(f"Sample {i}: True={true_label}, Pred={pred_label}, Confidence={conf:.3f}")
```

---

## Exercise 8: Complete End-to-End Practice

Write a complete PyTorch training script from scratch using the wine dataset. Include:
1. Data loading and preprocessing
2. Train/test split
3. Tensor conversion
4. Model definition
5. Loss function and optimizer
6. Training loop with batching
7. Evaluation with accuracy

**Write this completely from memory without looking back at the previous exercises.**

---

## Self-Check Questions

After completing all exercises, answer these questions:

1. What are the 4 essential steps in every training iteration?
2. When do you call `zero_grad()` and why?
3. What's the difference between `model.train()` and `model.eval()`?
4. Why do we use `torch.no_grad()` during evaluation?
5. What dtype should you use for input features vs. target labels?
6. How do you get class predictions from model outputs?

---

## Answer Key Patterns to Memorize

**Data Loading Pattern:**
```python
dataset = load_dataset()
X = dataset.data
y = dataset.target
```

**Tensor Conversion Pattern:**
```python
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)
```

**Model Definition Pattern:**
```python
class Net(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.layers = nn.Sequential(...)
    
    def forward(self, x):
        return self.layers(x)
```

**Training Loop Pattern:**
```python
for epoch in range(num_epochs):
    outputs = model(X)
    loss = criterion(outputs, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

**Evaluation Pattern:**
```python
model.eval()
with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == y_test).float().mean()
```