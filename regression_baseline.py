import json
import os
import time
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ==========================================================
# 1. CONFIGURACIÓN DEL DISPOSITIVO
# ==========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Entrenando en: {device}")
if torch.cuda.is_available():
    print(f"🎮 GPU Detectada: {torch.cuda.get_device_name(0)}")


# ==========================================================
# 2. PREPROCESAMIENTO
# ==========================================================
data = pd.read_csv("WeatherJena.csv")


# Eliminar columna de fecha
data = data.drop(columns=["Date Time"])

y = data['T (degC)']
X = data.drop('T (degC)', axis=1)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)


# ==========================================================
# 3. DATASET
# ==========================================================
class WeatherData(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(np.array(x), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


train_loader = DataLoader(WeatherData(X_train, y_train), batch_size=64, shuffle=True, pin_memory=True)
val_loader   = DataLoader(WeatherData(X_val, y_val), batch_size=64, shuffle=False, pin_memory=True)
test_loader  = DataLoader(WeatherData(X_test, y_test), batch_size=64, shuffle=False, pin_memory=True)


# ==========================================================
# 4. MODELO BASE
# ==========================================================
from Arquitectura import DeepWeather

input_dim = X_train.shape[1]
model = DeepWeather(input_dim).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# Número total de parámetros
total_params = sum(p.numel() for p in model.parameters())
print(f"📌 Total parámetros: {total_params}")


# ==========================================================
# 5. ENTRENAMIENTO (60 ÉPOCAS)
# ==========================================================
epochs = 60
train_losses = []
val_losses = []
epoch_times = []

print("\n--- Iniciando Entrenamiento ---")

for e in range(epochs):

    start_time = time.time()

    model.train()
    running_loss = 0.0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_train_loss = running_loss / len(train_loader.dataset)
    train_losses.append(epoch_train_loss)

    # VALIDACIÓN
    model.eval()
    running_val_loss = 0.0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_val_loss += loss.item() * inputs.size(0)

    epoch_val_loss = running_val_loss / len(val_loader.dataset)
    val_losses.append(epoch_val_loss)

    end_time = time.time()
    epoch_time = end_time - start_time
    epoch_times.append(epoch_time)

    print(f"Epoch [{e+1}/{epochs}] | "
          f"Train: {epoch_train_loss:.4f} | "
          f"Val: {epoch_val_loss:.4f} | "
          f"Time: {epoch_time:.2f}s")

avg_epoch_time = np.mean(epoch_times)
print(f"\n⏱ Tiempo promedio por época: {avg_epoch_time:.2f}s")


# ==========================================================
# FUNCIÓN DE EVALUACIÓN
# ==========================================================
def evaluate_model(loader):
    model.eval()
    preds = []
    real = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds.extend(outputs.cpu().numpy())
            real.extend(targets.numpy())

    preds = np.array(preds).flatten()
    real = np.array(real).flatten()

    mse = mean_squared_error(real, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(real, preds)
    r2 = r2_score(real, preds)

    return rmse, r2, mae


# ==========================================================
# 6. MÉTRICAS VALIDACIÓN Y TEST
# ==========================================================
val_rmse, val_r2, val_mae = evaluate_model(val_loader)
test_rmse, test_r2, test_mae = evaluate_model(test_loader)

print("\n📊 RESULTADOS FINALES")
print("VALIDACIÓN:")
print(f"RMSE: {val_rmse:.4f} | R2: {val_r2:.4f}")

print("TEST:")
print(f"RMSE: {test_rmse:.4f} | R2: {test_r2:.4f}")


# ==========================================================
# 7. GUARDAR RESULTADOS
# ==========================================================
os.makedirs("results", exist_ok=True)

results = {
    "params": total_params,
    "avg_epoch_time": float(avg_epoch_time),
    "val_rmse": float(val_rmse),
    "val_r2": float(val_r2),
    "test_rmse": float(test_rmse),
    "test_r2": float(test_r2)
}

with open("results/base_results_5.json", "w") as f:
    json.dump(results, f, indent=4)

torch.save(model.state_dict(), "results/base_model_5.pth")

loss_df = pd.DataFrame({
    "epoch": range(1, epochs+1),
    "train_loss": train_losses,
    "val_loss": val_losses
})
loss_df.to_csv("results/loss_history_5.csv", index=False)

plt.figure(figsize=(10,5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid()
plt.savefig("results/loss_curve_5.png")
plt.close()

print("\n✅ Modelo base completamente guardado.")
print("📁 Archivos en carpeta 'results/'")