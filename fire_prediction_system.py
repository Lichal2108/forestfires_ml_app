"""
Sistema de Clasificación para Predicción de Incendios Forestales
Desarrollado por: Asistente IA
Fecha: 2024

Este script implementa un sistema completo de machine learning para predecir
la ocurrencia de incendios forestales usando datos meteorológicos.
"""

# =============================================================================
# TAREA 1: IMPORTAR LIBRERÍAS Y PREPARAR DATOS
# =============================================================================

# Importar librerías necesarias
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# Importar funciones de sklearn para división de datos y validación cruzada
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

# Importar métricas de clasificación
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Importar los 4 modelos de clasificación
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Importar warnings para suprimir mensajes no deseados
import warnings
import time
warnings.filterwarnings('ignore')

print("[OK] Todas las librerias importadas correctamente")

# =============================================================================
# CARGAR Y PREPARAR LOS DATOS
# =============================================================================

def cargar_y_preparar_datos():
    """
    Carga el dataset y realiza la preparación inicial de los datos
    """
    try:
        # Cargar el archivo CSV
        print("Cargando dataset...")
        df = pd.read_csv('final_dataset.csv')
        print(f"[OK] Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
        
        # Mostrar información básica del dataset
        print("\nInformación del dataset:")
        print(f"- Columnas: {list(df.columns)}")
        print(f"- Tipos de datos:\n{df.dtypes}")
        print(f"- Valores nulos por columna:\n{df.isnull().sum()}")
        
        # Limpieza básica: eliminar filas con valores nulos
        print("\nRealizando limpieza de datos...")
        df_clean = df.dropna()
        print(f"[OK] Datos limpiados: {df_clean.shape[0]} filas restantes")
        
        # Reducir el dataset a 10,000 muestras para acelerar el entrenamiento
        print("\nReduciendo dataset a 10,000 muestras para optimizar tiempo de entrenamiento...")
        if len(df_clean) > 10000:
            df_clean = df_clean.sample(n=10000, random_state=42)
            print(f"[OK] Dataset reducido a: {df_clean.shape[0]} filas")
        else:
            print(f"[OK] Dataset ya tiene {df_clean.shape[0]} filas (no se requiere reducción)")
        
        # Definir características (X) y variable objetivo (y)
        print("\nDefiniendo características y variable objetivo...")
        X = df_clean.drop(['occured'], axis=1)  # Todas las columnas excepto 'occured'
        y = df_clean['occured']  # Variable objetivo
        
        print(f"[OK] Características (X): {X.shape[1]} columnas")
        print(f"[OK] Variable objetivo (y): {y.shape[0]} muestras")
        print(f"[OK] Distribución de clases: {y.value_counts().to_dict()}")
        
        # Estandarizar las características
        print("\nEstandarizando características...")
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(X)
        x_scaled = pd.DataFrame(x_scaled, columns=X.columns)
        print("[OK] Características estandarizadas con StandardScaler")
        
        # Dividir los datos en entrenamiento (80%) y prueba (20%)
        print("\nDividiendo datos en conjuntos de entrenamiento y prueba...")
        X_train, X_test, y_train, y_test = train_test_split(
            x_scaled, y, 
            test_size=0.2, 
            random_state=42, 
            stratify=y  # Mantener proporción de clases
        )
        
        print(f"[OK] Conjunto de entrenamiento: {X_train.shape[0]} muestras")
        print(f"[OK] Conjunto de prueba: {X_test.shape[0]} muestras")
        print(f"[OK] Proporción de entrenamiento: {X_train.shape[0]/(X_train.shape[0]+X_test.shape[0])*100:.1f}%")
        print(f"[OK] Proporción de prueba: {X_test.shape[0]/(X_train.shape[0]+X_test.shape[0])*100:.1f}%")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'scaler': scaler,
            'feature_names': X.columns.tolist(),
            'df_original': df_clean
        }
        
    except FileNotFoundError:
        print("[ERROR] Error: No se encontró el archivo 'final_dataset.csv'")
        print("Asegúrate de que el archivo esté en el directorio correcto.")
        return None
    except Exception as e:
        print(f"[ERROR] Error al cargar los datos: {str(e)}")
        return None

# =============================================================================
# TAREA 2: ENTRENAR Y EVALUAR MODELOS DE MACHINE LEARNING
# =============================================================================

def entrenar_y_evaluar_modelos(data):
    """
    Entrena y evalúa los 4 modelos de clasificación especificados
    """
    print("\n" + "="*60)
    print("TAREA 2: ENTRENAMIENTO Y EVALUACION DE MODELOS")
    print("="*60)
    
    # Extraer los datos preparados
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Definir diccionario de modelos
    print("\nDefiniendo modelos de clasificacion...")
    modelos = {
        # Modelos de Caja Blanca
        'Regresion Logistica': LogisticRegression(random_state=42, max_iter=1000),
        'Arbol de Decision': DecisionTreeClassifier(random_state=42),
        
        # Modelos de Caja Negra
        'Random Forest': RandomForestClassifier(random_state=42),
        'Maquina de Vectores de Soporte (SVM)': SVC(random_state=42)
    }
    
    print(f"[OK] {len(modelos)} modelos definidos:")
    for nombre in modelos.keys():
        print(f"  - {nombre}")
    
    # Lista para almacenar resultados
    resultados = []
    
    # Configurar validación cruzada
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    print("\n[OK] Validacion cruzada configurada con K=5")
    
    # Iterar a través de cada modelo
    print("\n" + "-"*60)
    print("ENTRENANDO Y EVALUANDO MODELOS")
    print("-"*60)
    
    for nombre_modelo, modelo in modelos.items():
        print(f"\n--- {nombre_modelo.upper()} ---")
        
        try:
            # Iniciar medición de tiempo total
            tiempo_inicio = time.time()
            
            # 1. Validación cruzada
            print("Realizando validacion cruzada...")
            cv_tiempo_inicio = time.time()
            cv_scores = cross_val_score(modelo, X_train, y_train, cv=kfold, scoring='accuracy')
            cv_tiempo_fin = time.time()
            cv_accuracy_promedio = cv_scores.mean()
            cv_std = cv_scores.std()
            cv_tiempo = cv_tiempo_fin - cv_tiempo_inicio
            
            print(f"[OK] Accuracy promedio (CV): {cv_accuracy_promedio:.4f} (+/- {cv_std*2:.4f})")
            print(f"[OK] Tiempo validación cruzada: {cv_tiempo:.2f} segundos")
            
            # 2. Entrenar modelo en conjunto completo
            print("Entrenando modelo en conjunto completo...")
            entrenamiento_tiempo_inicio = time.time()
            modelo.fit(X_train, y_train)
            entrenamiento_tiempo_fin = time.time()
            entrenamiento_tiempo = entrenamiento_tiempo_fin - entrenamiento_tiempo_inicio
            print(f"[OK] Modelo entrenado exitosamente en {entrenamiento_tiempo:.2f} segundos")
            
            # 3. Realizar predicciones
            print("Realizando predicciones en conjunto de prueba...")
            prediccion_tiempo_inicio = time.time()
            y_pred = modelo.predict(X_test)
            prediccion_tiempo_fin = time.time()
            prediccion_tiempo = prediccion_tiempo_fin - prediccion_tiempo_inicio
            print(f"[OK] Predicciones completadas: {len(y_pred)} muestras en {prediccion_tiempo:.2f} segundos")
            
            # 4. Calcular métricas finales
            print("Calculando metricas finales...")
            metricas_tiempo_inicio = time.time()
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            metricas_tiempo_fin = time.time()
            metricas_tiempo = metricas_tiempo_fin - metricas_tiempo_inicio
            
            # Calcular tiempo total
            tiempo_total = time.time() - tiempo_inicio
            
            # Mostrar métricas en consola
            print("\nMETRICAS FINALES:")
            print(f"  - Accuracy:  {accuracy:.4f}")
            print(f"  - Precision: {precision:.4f}")
            print(f"  - Recall:    {recall:.4f}")
            print(f"  - F1-Score:  {f1:.4f}")
            print(f"  - Tiempo total: {tiempo_total:.2f} segundos")
            
            # 5. Almacenar resultados
            resultado = {
                'nombre': nombre_modelo,
                'modelo': modelo,
                'cv_accuracy': cv_accuracy_promedio,
                'cv_std': cv_std,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'tiempo_total': tiempo_total,
                'tiempo_cv': cv_tiempo,
                'tiempo_entrenamiento': entrenamiento_tiempo,
                'tiempo_prediccion': prediccion_tiempo,
                'tiempo_metricas': metricas_tiempo,
                'y_pred': y_pred,
                'y_test': y_test
            }
            resultados.append(resultado)
            
            print(f"[OK] Resultados almacenados para {nombre_modelo}")
            
        except Exception as e:
            print(f"[ERROR] Error al procesar {nombre_modelo}: {str(e)}")
            continue
    
    # Mostrar resumen de resultados
    print("\n" + "="*60)
    print("RESUMEN DE RESULTADOS")
    print("="*60)
    
    if resultados:
        print(f"\n{'Modelo':<30} {'CV Accuracy':<12} {'Test Accuracy':<12} {'F1-Score':<10} {'Tiempo (s)':<10}")
        print("-" * 80)
        
        for resultado in resultados:
            print(f"{resultado['nombre']:<30} "
                  f"{resultado['cv_accuracy']:<12.4f} "
                  f"{resultado['accuracy']:<12.4f} "
                  f"{resultado['f1_score']:<10.4f} "
                  f"{resultado['tiempo_total']:<10.2f}")
        
        # Encontrar el mejor modelo por F1-Score
        mejor_modelo = max(resultados, key=lambda x: x['f1_score'])
        print(f"\n[OK] Mejor modelo: {mejor_modelo['nombre']} (F1-Score: {mejor_modelo['f1_score']:.4f})")
        
        # Encontrar el modelo más rápido
        modelo_rapido = min(resultados, key=lambda x: x['tiempo_total'])
        print(f"[OK] Modelo más rápido: {modelo_rapido['nombre']} ({modelo_rapido['tiempo_total']:.2f} segundos)")
        
        return resultados
    else:
        print("[ERROR] No se pudieron entrenar modelos exitosamente")
        return None

# =============================================================================
# TAREA 3: INTERFAZ GRÁFICA Y CONSOLIDACIÓN
# =============================================================================

def crear_interfaz_grafica(resultados_modelos):
    """
    Crea una interfaz gráfica con tkinter para mostrar los resultados de los modelos
    """
    print("\n" + "="*60)
    print("TAREA 3: CREANDO INTERFAZ GRAFICA")
    print("="*60)
    
    if not resultados_modelos:
        print("[ERROR] No hay resultados para mostrar en la interfaz")
        return None
    
    try:
        # Crear ventana principal
        print("Creando ventana principal...")
        root = tk.Tk()
        root.title("Sistema de Predicción de Incendios Forestales - Resultados de Modelos")
        root.geometry("900x600")
        root.configure(bg='#f0f0f0')
        
        # Configurar estilo
        style = ttk.Style()
        style.theme_use('clam')
        
        # Título principal
        print("Configurando título principal...")
        titulo_frame = tk.Frame(root, bg='#f0f0f0')
        titulo_frame.pack(pady=20)
        
        titulo_label = tk.Label(
            titulo_frame, 
            text="Resultados de Evaluación de Modelos ML", 
            font=('Arial', 16, 'bold'),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        titulo_label.pack()
        
        subtitulo_label = tk.Label(
            titulo_frame, 
            text="Predicción de Incendios Forestales", 
            font=('Arial', 12),
            bg='#f0f0f0',
            fg='#7f8c8d'
        )
        subtitulo_label.pack()
        
        # Frame para la tabla
        print("Creando tabla de resultados...")
        tabla_frame = tk.Frame(root, bg='#f0f0f0')
        tabla_frame.pack(pady=20, padx=20, fill='both', expand=True)
        
        # Crear Treeview (tabla)
        columnas = ('Modelo', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'Tiempo (s)')
        tabla = ttk.Treeview(tabla_frame, columns=columnas, show='headings', height=8)
        
        # Configurar columnas
        tabla.heading('Modelo', text='Modelo')
        tabla.heading('Accuracy', text='Accuracy')
        tabla.heading('Precision', text='Precision')
        tabla.heading('Recall', text='Recall')
        tabla.heading('F1-Score', text='F1-Score')
        tabla.heading('Tiempo (s)', text='Tiempo (s)')
        
        # Configurar ancho de columnas
        tabla.column('Modelo', width=180, anchor='w')
        tabla.column('Accuracy', width=100, anchor='center')
        tabla.column('Precision', width=100, anchor='center')
        tabla.column('Recall', width=100, anchor='center')
        tabla.column('F1-Score', width=100, anchor='center')
        tabla.column('Tiempo (s)', width=100, anchor='center')
        
        # Scrollbar para la tabla
        scrollbar = ttk.Scrollbar(tabla_frame, orient='vertical', command=tabla.yview)
        tabla.configure(yscrollcommand=scrollbar.set)
        
        # Poblar tabla con resultados
        print("Poblando tabla con resultados...")
        for i, resultado in enumerate(resultados_modelos):
            # Formatear valores a 4 decimales
            accuracy = f"{resultado['accuracy']:.4f}"
            precision = f"{resultado['precision']:.4f}"
            recall = f"{resultado['recall']:.4f}"
            f1_score = f"{resultado['f1_score']:.4f}"
            tiempo = f"{resultado['tiempo_total']:.2f}"
            
            # Insertar fila en la tabla
            tabla.insert('', 'end', values=(
                resultado['nombre'],
                accuracy,
                precision,
                recall,
                f1_score,
                tiempo
            ))
        
        # Empaquetar tabla y scrollbar
        tabla.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Frame para información adicional
        print("Agregando información adicional...")
        info_frame = tk.Frame(root, bg='#f0f0f0')
        info_frame.pack(pady=10)
        
        # Encontrar el mejor modelo y el más rápido
        mejor_modelo = max(resultados_modelos, key=lambda x: x['f1_score'])
        modelo_rapido = min(resultados_modelos, key=lambda x: x['tiempo_total'])
        
        mejor_label = tk.Label(
            info_frame,
            text=f"🏆 Mejor Modelo: {mejor_modelo['nombre']} (F1-Score: {mejor_modelo['f1_score']:.4f})",
            font=('Arial', 12, 'bold'),
            bg='#f0f0f0',
            fg='#27ae60'
        )
        mejor_label.pack()
        
        rapido_label = tk.Label(
            info_frame,
            text=f"⚡ Más Rápido: {modelo_rapido['nombre']} ({modelo_rapido['tiempo_total']:.2f}s)",
            font=('Arial', 12, 'bold'),
            bg='#f0f0f0',
            fg='#3498db'
        )
        rapido_label.pack()
        
        # Información del dataset
        dataset_info = tk.Label(
            info_frame,
            text="Dataset: 10,000 muestras | Entrenamiento: 8,000 | Prueba: 2,000",
            font=('Arial', 10),
            bg='#f0f0f0',
            fg='#7f8c8d'
        )
        dataset_info.pack()
        
        # Botón de cerrar
        print("Agregando botón de cerrar...")
        boton_frame = tk.Frame(root, bg='#f0f0f0')
        boton_frame.pack(pady=20)
        
        cerrar_boton = tk.Button(
            boton_frame,
            text="Cerrar",
            command=root.quit,
            font=('Arial', 12),
            bg='#e74c3c',
            fg='white',
            padx=20,
            pady=10,
            relief='flat',
            cursor='hand2'
        )
        cerrar_boton.pack()
        
        print("[OK] Interfaz gráfica creada exitosamente")
        print("[OK] Tabla poblada con resultados formateados")
        print("[OK] Ventana lista para mostrar")
        
        return root
        
    except Exception as e:
        print(f"[ERROR] Error al crear la interfaz gráfica: {str(e)}")
        return None

# Ejecutar la preparación de datos
if __name__ == "__main__":
    print("="*60)
    print("SISTEMA DE PREDICCIÓN DE INCENDIOS FORESTALES")
    print("="*60)
    
    # Cargar y preparar datos
    data = cargar_y_preparar_datos()
    
    if data is not None:
        print("\n" + "="*60)
        print("[OK] PREPARACION DE DATOS COMPLETADA EXITOSAMENTE")
        print("="*60)
        print("\nResumen:")
        print(f"- Dataset original: {data['df_original'].shape}")
        print(f"- Caracteristicas: {len(data['feature_names'])}")
        print(f"- Entrenamiento: {data['X_train'].shape[0]} muestras")
        print(f"- Prueba: {data['X_test'].shape[0]} muestras")
        print(f"- Caracteristicas utilizadas: {data['feature_names']}")
        
        # Ejecutar Tarea 2: Entrenar y evaluar modelos
        resultados_modelos = entrenar_y_evaluar_modelos(data)
        
        if resultados_modelos:
            print("\n" + "="*60)
            print("[OK] TAREA 2 COMPLETADA EXITOSAMENTE")
            print("="*60)
            print(f"Se entrenaron y evaluaron {len(resultados_modelos)} modelos.")
            print("Los resultados estan listos para la siguiente fase.")
            
            # Ejecutar Tarea 3: Crear interfaz gráfica
            print("\n" + "="*60)
            print("INICIANDO TAREA 3: INTERFAZ GRAFICA")
            print("="*60)
            
            ventana = crear_interfaz_grafica(resultados_modelos)
            
            if ventana:
                print("\n" + "="*60)
                print("[OK] TAREA 3 COMPLETADA EXITOSAMENTE")
                print("="*60)
                print("Mostrando interfaz gráfica...")
                print("Cierra la ventana para finalizar el programa.")
                
                # Mostrar la ventana
                ventana.mainloop()
                
                print("\n[OK] Programa finalizado correctamente.")
            else:
                print("\n[ERROR] No se pudo crear la interfaz gráfica.")
        else:
            print("\n[ERROR] No se pudieron entrenar los modelos.")
    else:
        print("\n[ERROR] No se pudieron cargar los datos. Revisa el archivo CSV.")
