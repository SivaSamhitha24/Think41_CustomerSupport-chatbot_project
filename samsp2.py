import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import Sequential
from keras.layers import LSTM, Dropout, Dense, Conv1D, MaxPooling1D, Flatten
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor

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

# Reshaping for LSTM and CNN
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

# Splitting data for LightGBM
X_train_lgbm, X_val_lgbm, y_train_lgbm, y_val_lgbm = train_test_split(X_train.reshape(X_train.shape[0], -1), y_train, test_size=0.2, random_state=42)

# 1. Building the LSTM model
model_lstm = Sequential()
model_lstm.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model_lstm.add(Dropout(0.2))
model_lstm.add(LSTM(units=50, return_sequences=True))
model_lstm.add(Dropout(0.2))
model_lstm.add(LSTM(units=50, return_sequences=True))
model_lstm.add(Dropout(0.2))
model_lstm.add(LSTM(units=50))
model_lstm.add(Dropout(0.2))
model_lstm.add(Dense(units=1))

# Compiling the LSTM model
model_lstm.compile(optimizer='adam', loss='mean_squared_error')

# Fitting the LSTM model
model_lstm.fit(X_train, y_train, epochs=100, batch_size=32)

# 2. Building the CNN model
model_cnn = Sequential()
model_cnn.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)))
model_cnn.add(MaxPooling1D(pool_size=2))
model_cnn.add(Flatten())
model_cnn.add(Dense(50, activation='relu'))
model_cnn.add(Dense(1))

# Compiling the CNN model
model_cnn.compile(optimizer='adam', loss='mean_squared_error')

# Fitting the CNN model
model_cnn.fit(X_train, y_train, epochs=100, batch_size=32)

# 3. Building the LightGBM model
model_lgbm = LGBMRegressor()
model_lgbm.fit(X_train_lgbm, y_train_lgbm)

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

# Predicting the stock price with LSTM
predicted_stock_price_lstm = model_lstm.predict(X_test)
predicted_stock_price_lstm = sc.inverse_transform(predicted_stock_price_lstm)

# Predicting the stock price with CNN
predicted_stock_price_cnn = model_cnn.predict(X_test)
predicted_stock_price_cnn = sc.inverse_transform(predicted_stock_price_cnn)

# Preparing input for LightGBM
X_test_lgbm = X_test.reshape(X_test.shape[0], -1)

# Predicting the stock price with LightGBM
predicted_stock_price_lgbm = model_lgbm.predict(X_test_lgbm)
predicted_stock_price_lgbm = predicted_stock_price_lgbm.reshape(-1, 1)
predicted_stock_price_lgbm = sc.inverse_transform(predicted_stock_price_lgbm)

# Evaluation Metrics
def evaluate_model(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} - RMSE: {rmse:.3f}, MAE: {mae:.3f}, R²: {r2:.3f}")
    return rmse, mae, r2

# Evaluate LSTM model
rmse_lstm, mae_lstm, r2_lstm = evaluate_model(real_stock_price, predicted_stock_price_lstm, "LSTM")

# Evaluate CNN model
rmse_cnn, mae_cnn, r2_cnn = evaluate_model(real_stock_price, predicted_stock_price_cnn, "CNN")

# Evaluate LightGBM model
rmse_lgbm, mae_lgbm, r2_lgbm = evaluate_model(real_stock_price, predicted_stock_price_lgbm, "LightGBM")

# Visualizing the results
plt.plot(real_stock_price, color='black', label='TATA Real Stock Price')
plt.plot(predicted_stock_price_lstm, color='green', label='Predicted TATA Stock Price (LSTM)')
plt.plot(predicted_stock_price_cnn, color='blue', label='Predicted TATA Stock Price (CNN)')
plt.plot(predicted_stock_price_lgbm, color='red', label='Predicted TATA Stock Price (LGBM)')
plt.title('TATA Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('TATA Stock Price')
plt.legend()
plt.show()

# Bar Graph for Comparison
models = ['LSTM', 'CNN', 'LightGBM']
rmse_values = [rmse_lstm, rmse_cnn, rmse_lgbm]
mae_values = [mae_lstm, mae_cnn, mae_lgbm]
r2_values = [r2_lstm, r2_cnn, r2_lgbm]

# Plot RMSE
plt.figure(figsize=(10, 5))
plt.subplot(1, 3, 1)
plt.bar(models, rmse_values, color=['green', 'blue', 'red'])
plt.title('RMSE Comparison')
plt.ylabel('RMSE')

# Plot MAE
plt.subplot(1, 3, 2)
plt.bar(models, mae_values, color=['green', 'blue', 'red'])
plt.title('MAE Comparison')
plt.ylabel('MAE')

# Plot R²
plt.subplot(1, 3, 3)
plt.bar(models, r2_values, color=['green', 'blue', 'red'])
plt.title('R² Comparison')
plt.ylabel('R² Score')

plt.tight_layout()
plt.show()
