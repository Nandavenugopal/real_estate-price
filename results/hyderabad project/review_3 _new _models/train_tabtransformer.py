import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.metrics import mean_squared_error
from math import sqrt
import joblib
from tab_transformer_pytorch import TabTransformer

# ---------------- Load Data ----------------
df = pd.read_excel("newhouseprice.xlsx").copy()

# Outlier removal
df['price_per_sqft'] = df['price'] / df['area_sqft']
low, high = df['price_per_sqft'].quantile([0.01, 0.99])
df = df[(df['price_per_sqft'] >= low) & (df['price_per_sqft'] <= high)]

# Target transform
df['log_price'] = np.log(df['price'])

# Extra engineered features
df['area_per_bhk'] = df['area_sqft'] / df['bhk'].replace({0:1})
df['loc_mean_pps'] = df.groupby('location')['price_per_sqft'].transform('mean')

# Features to use
features = [
    'area_sqft','bhk','bath','balcony','parking','age',
    'area_per_bhk','loc_mean_pps','property_type','furnishing'
]
target = 'log_price'

# Categorical & numeric groups
cat_cols = ['property_type','furnishing']
num_cols = [c for c in features if c not in cat_cols]

# Encode categorical
enc = OrdinalEncoder()
df[cat_cols] = enc.fit_transform(df[cat_cols])

# Scale numeric
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# Split feature groups
X_categ = df[cat_cols].values.astype(np.int64)
X_cont = df[num_cols].values.astype(np.float32)
y = df[target].values.astype(np.float32)

Xc_train, Xc_test, Xn_train, Xn_test, y_train, y_test = train_test_split(
    X_categ, X_cont, y, test_size=0.2, random_state=42
)

device = torch.device("cpu")

# ---------------- Create Model ----------------
model = TabTransformer(
    categories=[len(df[c].unique()) for c in cat_cols],  # unique category sizes
    num_continuous=len(num_cols),
    dim=64,
    depth=4,
    heads=4
).to(device)

optimizer = Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# Convert to tensors
Xc_train_t = torch.tensor(Xc_train, dtype=torch.long).to(device)
Xn_train_t = torch.tensor(Xn_train, dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)

Xc_test_t = torch.tensor(Xc_test, dtype=torch.long).to(device)
Xn_test_t = torch.tensor(Xn_test, dtype=torch.float32).to(device)
y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

# ---------------- Train ----------------
print("Training TabTransformer...")
for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    
    preds = model(Xc_train_t, Xn_train_t).squeeze()
    loss = loss_fn(preds, y_train_t)
    loss.backward()
    optimizer.step()

# ---------------- Evaluate ----------------
model.eval()
with torch.no_grad():
    pred_log = model(Xc_test_t, Xn_test_t).squeeze().cpu().numpy()

rmse_log = sqrt(mean_squared_error(y_test, pred_log))
rmse_price = sqrt(mean_squared_error(np.exp(y_test), np.exp(pred_log)))

print("\nTabTransformer RMSE (log):", rmse_log)
print("TabTransformer RMSE (price):", rmse_price)

# ---------------- Save Model ----------------
torch.save(model.state_dict(), "tabtransformer_weights.pth")

joblib.dump({
    "encoder": enc,
    "scaler": scaler,
    "categorical_columns": cat_cols,
    "numeric_columns": num_cols,
    "feature_order": features
}, "tabtransformer_metadata.joblib")

print("\nSaved Model Weights → tabtransformer_weights.pth")
print("Saved Metadata → tabtransformer_metadata.joblib")
