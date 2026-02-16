import tkinter as tk
import os
from tkinter import ttk, filedialog, messagebox
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError
from sklearn.preprocessing import MinMaxScaler

# Función para seleccionar la carpeta de los modelos
def seleccionar_carpeta():
    carpeta = filedialog.askdirectory(title="Selecciona la carpeta con los modelos")
    if not carpeta:  # Si el usuario cancela, muestra un error y cierra la aplicación
        messagebox.showerror("Error", "No seleccionaste ninguna carpeta. La aplicación se cerrará.")
        root.destroy()
    return carpeta

# Crear ventana principal
root = tk.Tk()
root.withdraw()  # Ocultar la ventana principal mientras se elige la carpeta
ruta_base = seleccionar_carpeta()
root.deiconify()  # Mostrar la ventana principal después de elegir la carpeta

# Cargar modelos y herramientas usando la ruta base
rf_model = joblib.load(os.path.join(ruta_base, "random_forest_model.pkl"))
lstm_model = load_model(os.path.join(ruta_base, 'lstm_model.h5'), compile=False)  # Cargar el modelo LSTM sin compilar
lstm_model.compile(optimizer='adam', loss=MeanSquaredError())  # Recompilar con la función de pérdida correcta
scaler = joblib.load(os.path.join(ruta_base, "scaler.pkl"))  # Cargar el scaler
le = joblib.load(os.path.join(ruta_base, "label_encoder.pkl"))  # Cargar el LabelEncoder

# Crear ventana principal
root = tk.Tk()
root.title("Predicción y Clasificación de Consumo de Energía")
root.geometry("600x400")  # Tamaño inicial de la ventana

# Estilos
style = ttk.Style()
style.configure("TFrame", background="#f0f0f0")
style.configure("TLabel", background="#f0f0f0", font=("Arial", 12))
style.configure("TButton", font=("Arial", 12), padding=10)
style.configure("TCombobox", font=("Arial", 12))
style.configure("TScale", font=("Arial", 12))

# Función para abrir la ventana de predicción (LSTM)
def abrir_prediccion():
    ventana_prediccion = tk.Toplevel(root)
    ventana_prediccion.title("Predicción de Consumo (LSTM)")
    ventana_prediccion.geometry("500x480")

    # Frame principal
    frame = ttk.Frame(ventana_prediccion)
    frame.pack(pady=20, padx=20, fill="both", expand=True)

    # Listas desplegables y controles deslizantes para cada característica
    ttk.Label(frame, text="Global Active Power:").grid(row=0, column=0, pady=5, sticky="w")
    scale_active_power = tk.Scale(frame, from_=0, to=10, resolution=0.1, orient="horizontal", length=300)
    scale_active_power.grid(row=0, column=1, pady=5)

    ttk.Label(frame, text="Global Reactive Power:").grid(row=1, column=0, pady=5, sticky="w")
    scale_reactive_power = tk.Scale(frame, from_=0, to=1, resolution=0.01, orient="horizontal", length=300)
    scale_reactive_power.grid(row=1, column=1, pady=5)

    ttk.Label(frame, text="Voltage:").grid(row=2, column=0, pady=5, sticky="w")
    scale_voltage = tk.Scale(frame, from_=220, to=250, resolution=0.1, orient="horizontal", length=300)
    scale_voltage.grid(row=2, column=1, pady=5)

    ttk.Label(frame, text="Global Intensity:").grid(row=3, column=0, pady=5, sticky="w")
    scale_intensity = tk.Scale(frame, from_=0, to=30, resolution=0.1, orient="horizontal", length=300)
    scale_intensity.grid(row=3, column=1, pady=5)

    ttk.Label(frame, text="Hora (0-23):").grid(row=4, column=0, pady=5, sticky="w")
    combo_hora = ttk.Combobox(frame, values=[str(i) for i in range(24)], state="readonly", width=10)
    combo_hora.grid(row=4, column=1, pady=5, sticky="w")

    ttk.Label(frame, text="Fin de semana (0: No, 1: Sí):").grid(row=5, column=0, pady=5, sticky="w")
    combo_weekend = ttk.Combobox(frame, values=["0", "1"], state="readonly", width=10)
    combo_weekend.grid(row=5, column=1, pady=5, sticky="w")

    # Función de predicción
    def predecir_lstm():
        try:
            # Obtener los valores ingresados por el usuario
            active_power = scale_active_power.get()
            reactive_power = scale_reactive_power.get()
            voltage = scale_voltage.get()
            intensity = scale_intensity.get()
            hour = int(combo_hora.get())
            weekend = int(combo_weekend.get())

            # Crear un array con los valores ingresados
            input_data = np.array([[active_power, reactive_power, voltage, intensity, hour, weekend]])

            # Escalar los datos
            input_scaled = scaler.transform(input_data)

            # Crear una secuencia de 10 pasos de tiempo (repetir los valores)
            sequence = np.tile(input_scaled, (10, 1)).reshape(1, 10, -1)

            # Realizar la predicción
            prediction = lstm_model.predict(sequence)[0][0]

            # Invertir la escala de la predicción
            prediction_inv = scaler.inverse_transform([[prediction, 0, 0, 0, 0, 0]])[0][0]
            #print(prediction_inv)

            # Mostrar el resultado
            label_result.config(text=f"Predicción del consumo: {prediction_inv:.2f} kW", foreground="green")

        except Exception as e:
            # Mostrar el error en la interfaz
            label_result.config(text=f"Error: {e}", foreground="red")
            #print(f"Error: {e}")  # Depuración en la consola

    # Botón para realizar la predicción
    ttk.Button(frame, text="Predecir", command=predecir_lstm).grid(row=6, column=0, columnspan=2, pady=20)

    # Etiqueta para mostrar el resultado
    label_result = ttk.Label(frame, text="Resultado: ", font=("Arial", 12, "bold"))
    label_result.grid(row=7, column=0, columnspan=2)

# Función para abrir la ventana de clasificación (Random Forest)
def abrir_clasificacion():
    ventana_clasificacion = tk.Toplevel(root)
    ventana_clasificacion.title("Clasificación del Consumo (Random Forest)")
    ventana_clasificacion.geometry("500x400")

    # Frame principal
    frame = ttk.Frame(ventana_clasificacion)
    frame.pack(pady=20, padx=20, fill="both", expand=True)

    # Opciones para listas desplegables
    horas = [str(i) for i in range(24)]  # 0 a 23 horas
    dias_semana = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    opciones_fin_semana = ["0 (No)", "1 (Sí)"]

    # Widgets para la clasificación
    ttk.Label(frame, text="Hora:").grid(row=0, column=0, pady=5, sticky="w")
    combo_hora = ttk.Combobox(frame, values=horas, state="readonly", width=10)
    combo_hora.grid(row=0, column=1, pady=5, sticky="w")

    ttk.Label(frame, text="Día de la semana:").grid(row=1, column=0, pady=5, sticky="w")
    combo_dia = ttk.Combobox(frame, values=dias_semana, state="readonly", width=10)
    combo_dia.grid(row=1, column=1, pady=5, sticky="w")

    ttk.Label(frame, text="Fin de semana:").grid(row=2, column=0, pady=5, sticky="w")
    combo_fin_semana = ttk.Combobox(frame, values=opciones_fin_semana, state="readonly", width=10)
    combo_fin_semana.grid(row=2, column=1, pady=5, sticky="w")

    ttk.Label(frame, text="Global Reactive Power:").grid(row=3, column=0, pady=5, sticky="w")
    scale_reactive_power = tk.Scale(frame, from_=0, to=1, resolution=0.01, orient="horizontal", length=300)
    scale_reactive_power.grid(row=3, column=1, pady=5)

    ttk.Label(frame, text="Voltaje:").grid(row=4, column=0, pady=5, sticky="w")
    scale_voltage = tk.Scale(frame, from_=220, to=250, resolution=0.1, orient="horizontal", length=300)
    scale_voltage.grid(row=4, column=1, pady=5)

    ttk.Label(frame, text="Global Intensity:").grid(row=5, column=0, pady=5, sticky="w")
    scale_intensity = tk.Scale(frame, from_=0, to=30, resolution=0.1, orient="horizontal", length=300)
    scale_intensity.grid(row=5, column=1, pady=5)

    # Función de clasificación
    def predecir_random_forest():
        try:
            input_data = np.array([[
                int(combo_hora.get()),
                dias_semana.index(combo_dia.get()),  # Convertir día a número
                int(combo_fin_semana.get()[0]),  # Extraer 0 o 1 del string
                scale_reactive_power.get(),
                scale_voltage.get(),
                scale_intensity.get()
            ]])

            prediction = rf_model.predict(input_data)[0]
            label_result.config(text=f"Clasificación del consumo: {le.inverse_transform([prediction])[0]}", foreground="green")

        except Exception as e:
            label_result.config(text=f"Error: {e}", foreground="red")

    # Botón para realizar la clasificación
    ttk.Button(frame, text="Clasificar", command=predecir_random_forest).grid(row=6, column=0, columnspan=2, pady=20)

    # Etiqueta para mostrar el resultado
    label_result = ttk.Label(frame, text="Resultado: ", font=("Arial", 12, "bold"))
    label_result.grid(row=7, column=0, columnspan=2)

# Botones en la ventana principal
ttk.Label(root, text="Seleccione una opción:", font=("Arial", 14, "bold")).pack(pady=20)
ttk.Button(root, text="Predecir Consumo (LSTM)", command=abrir_prediccion).pack(pady=10)
ttk.Button(root, text="Clasificar Consumo (Random Forest)", command=abrir_clasificacion).pack(pady=10)

# Ejecutar la aplicación
root.mainloop()