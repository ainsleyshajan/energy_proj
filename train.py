import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from keras.models import Sequential, load_model
from keras.layers import Dense
from keras.losses import MeanAbsoluteError # safer than "mae" string

# 1. Load dataset
df = pd.read_csv("data/energydata_complete.csv")

# 2. Preprocessing
df['date'] = pd.to_datetime(df['date'])
df['hour'] = df['date'].dt.hour
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df = df.drop(columns=['date'])


# Target & Features (only 12 selected features)
selected_features = [
    'T1', 'RH_1', 'lights', 'hour', 'day', 'month',
    'T_out', 'RH_out', 'Windspeed', 'Visibility', 'Press_mm_hg', 'Tdewpoint'
]
X = df[selected_features]
y = df['Appliances']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, "models/scaler.pkl")

# 3. Train ML Model (Random Forest)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("Random Forest MAE:", mean_absolute_error(y_test, y_pred_rf))
print("Random Forest R2:", r2_score(y_test, y_pred_rf))
joblib.dump(rf, "models/rf_model.pkl")

# 4. Train DL Model (ANN)
dl_model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1)
])
dl_model.compile(optimizer='adam', loss=MeanAbsoluteError()) # safer for saving/loading
dl_model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1, verbose=1)
dl_model.save("models/dl_model.h5")

# Evaluate DL model
y_pred_dl = dl_model.predict(X_test).flatten()
print("DL MAE:", mean_absolute_error(y_test, y_pred_dl))
print("DL R2:", r2_score(y_test, y_pred_dl))
