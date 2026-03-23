import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, LSTM, Dropout, Dense
import lightgbm as lgb

# Load the dataset
url = 'https://raw.githubusercontent.com/mwitiderrick/stockprice/master/NSE-TATAGLOBAL.csv'
dataset_train = pd.read_csv(url)
training_set = dataset_train.iloc[:, 1:2].values  # Select the 'Open' column

# Feature scaling
sc = MinMaxScaler(feature_range=(0, 1))
training_set_scaled = sc.fit_transform(training_set)

# Creating the training set
X_train = []
y_train = []

for i in range(60, len(training_set_scaled)):
    X_train.append(training_set_scaled[i-60:i, 0])
    y_train.append(training_set_scaled[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)

# Reshaping for CNN-LSTM
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

# Load the test set
url_test = 'https://raw.githubusercontent.com/mwitiderrick/stockprice/master/tatatest.csv'
dataset_test = pd.read_csv(url_test)
real_stock_price = dataset_test.iloc[:, 1:2].values  # Select the 'Open' column

# Preparing the input for prediction
dataset_total = pd.concat((dataset_train['Open'], dataset_test['Open']), axis=0)
inputs = dataset_total[len(dataset_total) - len(dataset_test) - 60:].values
inputs = inputs.reshape(-1, 1)
inputs = sc.transform(inputs)

X_test = []
for i in range(60, len(inputs)):
    X_test.append(inputs[i-60:i, 0])

X_test = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

### 1. CNN-LSTM Model ###
model_cnn_lstm = Sequential()
# CNN Layer
model_cnn_lstm.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)))
model_cnn_lstm.add(MaxPooling1D(pool_size=2))
# LSTM Layer
model_cnn_lstm.add(LSTM(units=50, return_sequences=True))
model_cnn_lstm.add(Dropout(0.2))
model_cnn_lstm.add(LSTM(units=50))
model_cnn_lstm.add(Dropout(0.2))
# Dense Layer
model_cnn_lstm.add(Dense(units=1))
# Compile the model
model_cnn_lstm.compile(optimizer='adam', loss='mean_squared_error')
model_cnn_lstm.fit(X_train, y_train, epochs=100, batch_size=32)

# Predicting the stock price with CNN-LSTM
predicted_stock_price_cnn_lstm = model_cnn_lstm.predict(X_test)
predicted_stock_price_cnn_lstm = sc.inverse_transform(predicted_stock_price_cnn_lstm)

### 2. LSTM Model ###
model_lstm = Sequential()
model_lstm.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model_lstm.add(Dropout(0.2))
model_lstm.add(LSTM(units=50))
model_lstm.add(Dropout(0.2))
model_lstm.add(Dense(units=1))
model_lstm.compile(optimizer='adam', loss='mean_squared_error')
model_lstm.fit(X_train, y_train, epochs=100, batch_size=32)

# Predicting the stock price with LSTM
predicted_stock_price_lstm = model_lstm.predict(X_test)
predicted_stock_price_lstm = sc.inverse_transform(predicted_stock_price_lstm)

### 3. LightGBM Model ###
X_train_lgb = X_train.reshape(X_train.shape[0], X_train.shape[1])
X_test_lgb = X_test.reshape(X_test.shape[0], X_test.shape[1])

model_lgb = lgb.LGBMRegressor()
model_lgb.fit(X_train_lgb, y_train)

predicted_stock_price_lgbm = model_lgb.predict(X_test_lgb)
predicted_stock_price_lgbm = sc.inverse_transform(predicted_stock_price_lgbm.reshape(-1, 1))

### 4. Hybrid Model: LSTM + CNN + LGBM ###
# Averaging the predictions of all three models
predicted_stock_price_hybrid = (predicted_stock_price_lstm + predicted_stock_price_cnn_lstm + predicted_stock_price_lgbm) / 3

### Evaluation Metrics Function ###
def evaluate_model(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} - RMSE: {rmse:.3f}, MAE: {mae:.3f}, R²: {r2:.3f}")
    return rmse, mae, r2

# Evaluate CNN-LSTM
rmse_cnn_lstm, mae_cnn_lstm, r2_cnn_lstm = evaluate_model(real_stock_price, predicted_stock_price_cnn_lstm, "CNN-LSTM")

# Evaluate LSTM
rmse_lstm, mae_lstm, r2_lstm = evaluate_model(real_stock_price, predicted_stock_price_lstm, "LSTM")

# Evaluate LightGBM
rmse_lgbm, mae_lgbm, r2_lgbm = evaluate_model(real_stock_price, predicted_stock_price_lgbm, "LightGBM")

# Evaluate Hybrid Model (LSTM + CNN + LightGBM)
rmse_hybrid, mae_hybrid, r2_hybrid = evaluate_model(real_stock_price, predicted_stock_price_hybrid, "Hybrid (LSTM + CNN + LGBM)")

# Bar Graph for Comparison (Adding Hybrid)
models = ['LSTM', 'LightGBM', 'CNN-LSTM', 'Hybrid (LSTM + CNN + LGBM)']
rmse_values = [rmse_lstm, rmse_lgbm, rmse_cnn_lstm, rmse_hybrid]
mae_values = [mae_lstm, mae_lgbm, mae_cnn_lstm, mae_hybrid]
r2_values = [r2_lstm, r2_lgbm, r2_cnn_lstm, r2_hybrid]

# Plot RMSE
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.bar(models, rmse_values, color=['green', 'blue', 'purple', 'orange'])
plt.title('RMSE Comparison')
plt.ylabel('RMSE')

# Plot MAE
plt.subplot(1, 3, 2)
plt.bar(models, mae_values, color=['green', 'blue', 'purple', 'orange'])
plt.title('MAE Comparison')
plt.ylabel('MAE')

# Plot R²
plt.subplot(1, 3, 3)
plt.bar(models, r2_values, color=['green', 'blue', 'purple', 'orange'])
plt.title('R² Comparison')
plt.ylabel('R² Score')

plt.tight_layout()
plt.show()
