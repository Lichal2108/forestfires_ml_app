# Sistema de Predicción de Incendios Forestales

Este proyecto implementa un sistema completo de machine learning para predecir la ocurrencia de incendios forestales usando datos meteorológicos.

## Descripción del Dataset

El dataset `final_dataset.csv` contiene **118,858 muestras** con las siguientes características:

### Características (16 variables):
- `daynight_N`: Indicador día/noche
- `lat`: Latitud
- `lon`: Longitud  
- `fire_weather_index`: Índice meteorológico de fuego
- `pressure_mean`: Presión media
- `wind_direction_mean`: Dirección del viento media
- `wind_direction_std`: Desviación estándar de dirección del viento
- `solar_radiation_mean`: Radiación solar media
- `dewpoint_mean`: Punto de rocío medio
- `cloud_cover_mean`: Cobertura de nubes media
- `evapotranspiration_total`: Evapotranspiración total
- `humidity_min`: Humedad mínima
- `temp_mean`: Temperatura media
- `temp_range`: Rango de temperatura
- `wind_speed_max`: Velocidad máxima del viento
- `frp`: Fire Radiative Power

### Variable Objetivo:
- `occured`: Indica si ocurrió un incendio (1.0) o no (0.0)

## Distribución de Clases

El dataset está balanceado:
- **Incendios (1.0)**: 59,452 muestras (50.0%)
- **Sin incendios (0.0)**: 59,406 muestras (50.0%)

## Preparación de Datos Implementada

### ✅ Tarea 1 Completada:

1. **Importación de librerías**: Se importaron todas las librerías necesarias:
   - `pandas` para manipulación de datos
   - `tkinter` para interfaz gráfica
   - `sklearn` para modelos de ML y métricas
   - `matplotlib` y `seaborn` para visualizaciones

2. **Carga de datos**: Se cargó exitosamente el archivo `final_dataset.csv`

3. **Limpieza**: Se eliminaron valores nulos (no había ninguno en el dataset)

4. **Definición de variables**:
   - Características (X): 16 columnas (todas excepto 'occured')
   - Variable objetivo (y): columna 'occured'

5. **Estandarización**: Se aplicó `StandardScaler` para normalizar las características

6. **División de datos**:
   - **Entrenamiento**: 80% (95,086 muestras)
   - **Prueba**: 20% (23,772 muestras)
   - `random_state=42` para reproducibilidad
   - `stratify=y` para mantener proporción de clases

## Requisitos del Sistema

Para ejecutar el proyecto, instala las dependencias:

```bash
pip install -r requirements.txt
```

### Dependencias:
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.1.0
- matplotlib >= 3.5.0
- seaborn >= 0.11.0

## Uso

Para ejecutar la preparación de datos:

```bash
python fire_prediction_system.py
```

## Estructura del Proyecto

```
forestfires_ml_app/
├── final_dataset.csv          # Dataset principal
├── fire_prediction_system.py  # Script principal
├── requirements.txt           # Dependencias
└── README.md                 # Documentación
```

## Próximos Pasos

El sistema está listo para implementar:
- Entrenamiento de modelos de clasificación
- Validación cruzada
- Evaluación de métricas
- Interfaz gráfica de usuario
- Visualizaciones y reportes
