# Importaciones necesarias
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D, Flatten
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, r2_score
import joblib
import time

# Descargar el dataset en la carpeta especificada
path =kagglehub.dataset_download("uciml/electric-power-consumption-data-set")

path=path+'\\household_power_consumption.txt'


# Función para cargar y limpiar los datos
def load_and_clean_data(path):
    df = pd.read_csv(path, sep=';', na_values='?', low_memory=False)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df.set_index('DateTime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)
    df = df.apply(pd.to_numeric, errors='coerce')
    df.fillna(df.mean(), inplace=True)
    return df

# Análisis exploratorio de datos
def exploratory_analysis(df):
    print(df.describe())
    print(df.info())
    
    #plt.figure(figsize=(12, 6))
    #sns.histplot(df['Global_active_power'], bins=50, kde=True)
    #plt.xlabel('Global Active Power (kilowatts)')
    #plt.ylabel('Frecuencia')
    #plt.title('Distribución del Consumo Global de Energía')
    #plt.show()
    
    #plt.figure(figsize=(10, 6))
    #sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    #plt.title('Matriz de Correlación')
    #plt.show()

# Clasificación del consumo
def classify_consumption(df):
    df['Hour'] = df.index.hour
    df['DayOfWeek'] = df.index.dayofweek
    df['Weekend'] = (df['DayOfWeek'] >= 5).astype(int)
    
    thresh_low = df['Global_active_power'].quantile(0.33)
    thresh_high = df['Global_active_power'].quantile(0.66)
    df['Consumption_Level'] = np.where(df['Global_active_power'] <= thresh_low, 'Bajo',
                                       np.where(df['Global_active_power'] <= thresh_high, 'Medio', 'Alto'))
    le = LabelEncoder()
    df['Consumption_Level'] = le.fit_transform(df['Consumption_Level'])
    return df, le

def additional_preprocessing(df):
    # Estandarización (conservar el índice)
    scaler_standard = StandardScaler()
    standardized_data = scaler_standard.fit_transform(df[['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity']])
    df_standardized = pd.DataFrame(
        standardized_data,
        columns=['Global_active_power_std', 'Global_reactive_power_std', 'Voltage_std', 'Global_intensity_std'],
        index=df.index  
    )
    
    # PCA (conservar el índice)
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(df[['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity']])
    df_pca = pd.DataFrame(
        pca_data,
        columns=['PCA1', 'PCA2'],
        index=df.index  
    )
    
    # Concatenar (ahora los índices coinciden)
    df = pd.concat([df, df_standardized, df_pca], axis=1)
    return df, scaler_standard, pca

# Entrenamiento del modelo de clasificación (Random Forest)
def train_classification_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    
    with open('random_forest_model.pkl', 'wb') as model_file:
        pickle.dump(clf, model_file)
    print("Modelo de clasificación guardado correctamente.")

# Creación de secuencias para LSTM
def create_lstm_sequences(data, seq_length=10):
    X, y = [], []  # Listas para almacenar las secuencias de entrada (X) y las etiquetas de salida (y)
    
    for i in range(len(data) - seq_length):  # Itera sobre el dataset hasta el tamaño posible de secuencias
        X.append(data[i:i+seq_length, :])  # Agrega una ventana de 'seq_length' elementos a X
        y.append(data[i+seq_length, 0])    # La salida es el valor siguiente después de la secuencia
    
    return np.array(X), np.array(y)  # Convierte las listas en arrays de NumPy y los retorna

# Entrenamiento del modelo LSTM
def train_lstm_model(df):
    df['Hour'] = df.index.hour
    df['DayOfWeek'] = df.index.dayofweek
    df['Weekend'] = (df['DayOfWeek'] >= 5).astype(int)
    
    features = ['Global_active_power', 'Global_reactive_power', 'Voltage', 'Global_intensity', 'Hour', 'Weekend']
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled = scaler.fit_transform(df[features])
    
    seq_length = 10
    X, y = create_lstm_sequences(df_scaled, seq_length)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    model = Sequential([
        LSTM(50, activation='relu', return_sequences=True, input_shape=(seq_length, X.shape[2])),
        LSTM(50, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse')
    start_time = time.time()
    model.fit(X_train, y_train, epochs=3, batch_size=16, validation_data=(X_test, y_test), verbose=1)
    training_time = time.time() - start_time
    
    model.save("lstm_model.h5")
    print("Modelo LSTM guardado correctamente.")
    
    y_pred = model.predict(X_test)
    y_test_inv = scaler.inverse_transform(np.hstack((y_test.reshape(-1, 1), np.zeros((len(y_test), X.shape[2] - 1)))))[:, 0]
    y_pred_inv = scaler.inverse_transform(np.hstack((y_pred, np.zeros((len(y_pred), X.shape[2] - 1)))))[:, 0]
    
    mae = mean_absolute_error(y_test_inv, y_pred_inv)
    mse = mean_squared_error(y_test_inv, y_pred_inv)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_inv, y_pred_inv)
    
    print("Métricas del modelo LSTM:")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"Tiempo de entrenamiento: {training_time:.2f} segundos")
    
    #plt.figure(figsize=(12, 6))
    #plt.plot(y_test_inv, label="Real")
    #plt.plot(y_pred_inv, label="Predicción", linestyle="dashed")
    #plt.legend()
    #plt.title("Predicción de consumo con LSTM")
    #plt.show()
    
    joblib.dump(scaler, 'scaler.pkl')
    print("Scaler guardado correctamente.")
    
    return model

# Entrenamiento del modelo de Regresión Lineal
def train_linear_regression(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("Métricas de Regresión Lineal:")
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, R²: {r2:.4f}")
    print(f"Tiempo de entrenamiento: {training_time:.2f} segundos")
    
    return model

# Entrenamiento del modelo XGBoost
def train_xgboost(X, y):
    # Dividir los datos en conjuntos de entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Crear y entrenar el modelo
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Predecir en el conjunto de prueba
    y_pred = model.predict(X_test)
    
    # Calcular métricas
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Mostrar métricas
    print("Métricas de XGBoost:")
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, R²: {r2:.4f}")
    print(f"Tiempo de entrenamiento: {training_time:.2f} segundos")
    
    # Guardar el modelo entrenado
    model_filename = "xgboost_model.pkl"  # Nombre del archivo
    joblib.dump(model, model_filename)  # Guardar el modelo usando joblib
    print(f"Modelo XGBoost guardado en {model_filename}")
    
    return model

# Entrenamiento del modelo CNN
def train_cnn(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Redimensionar datos para CNN (agregar dimensión de canal)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse')
    start_time = time.time()
    model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test), verbose=1)
    training_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("Métricas de CNN:")
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, R²: {r2:.4f}")
    print(f"Tiempo de entrenamiento: {training_time:.2f} segundos")
    
    return model

# Análisis de complejidad
def analyze_complexity(models):
    for name, model in models.items():
        print(f"\nAnálisis de complejidad para {name}:")
        if hasattr(model, 'coef_'):
            print(f"Número de coeficientes: {len(model.coef_)}")
        if hasattr(model, 'feature_importances_'):
            print(f"Importancia de características: {model.feature_importances_}")
        if hasattr(model, 'count_params'):
            print(f"Número de parámetros del modelo: {model.count_params()}")

# Flujo principal
df = load_and_clean_data(path)
exploratory_analysis(df)
df, le = classify_consumption(df)
features = ['Hour', 'DayOfWeek', 'Weekend', 'Global_reactive_power', 'Voltage', 'Global_intensity']
train_classification_model(df[features], df['Consumption_Level'])
features = []
# Preprocesamiento adicional
df, scaler_standard, pca = additional_preprocessing(df)

# Entrenamiento de modelos
features = ['Hour', 'DayOfWeek', 'Weekend', 'Global_reactive_power', 'Voltage', 'Global_intensity', 
            'Global_active_power_std', 'Global_reactive_power_std', 'Voltage_std', 'Global_intensity_std', 'PCA1', 'PCA2']
target = 'Global_active_power'

# Entrenar modelos
linear_model = train_linear_regression(df[features], df[target])
xgboost_model = train_xgboost(df[features], df[target])
cnn_model = train_cnn(df[features].values, df[target].values)
lstm_model = train_lstm_model(df)

# Análisis de complejidad
models = {
    "Regresión Lineal": linear_model,
    "XGBoost": xgboost_model,
    "CNN": cnn_model,
    "LSTM": lstm_model
}
analyze_complexity(models)