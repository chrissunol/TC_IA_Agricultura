# Sistema Inteligente de Recomendación de Cultivos

Proyecto de curso que integra clasificación supervisada, lógica difusa y búsqueda genética para seleccionar características.

## Estado del paquete

El código descarga y procesa el dataset cuando se ejecuta. Las métricas se generan en `outputs/`; no se incluyen resultados inventados. Complete los campos entre corchetes del informe y actualice la exposición con los resultados reales obtenidos por el equipo.

## Dataset

Use el conjunto **Crop Recommendation** de Kaggle: <https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset>. Descargue `Crop_recommendation.csv` y colóquelo en `data/`. Debe contener las columnas `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` y `label`. Cite al autor y revise las condiciones de uso que muestre Kaggle al descargarlo.

El conjunto contiene recomendaciones de cultivos derivadas de condiciones de suelo y clima. No representa ensayos controlados de rendimiento ni garantiza que la etiqueta sea una recomendación agronómica válida para cualquier región. La aplicación es académica y debe abstenerse ante casos inciertos o alejados de los datos.

## Instalación

Requiere Python 3.10 o superior.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Ejecución

Desde la raíz del proyecto:

```powershell
python -m src.train --data data/Crop_recommendation.csv
```

El entrenamiento compara SVM y Random Forest, calcula validación cruzada estratificada y ejecuta un algoritmo genético que busca subconjuntos de variables maximizando F1 macro de Random Forest. La búsqueda genética usa solamente datos de entrenamiento; el conjunto de prueba queda reservado para la evaluación final.

El PDF del informe incluido es un borrador de artículo con campos para insertar los resultados reales. Después de entrenar, copie las métricas y la matriz de confusión de `outputs/` al informe y genere una versión final. El PDF de diapositivas es una base de 8 láminas con marcadores de resultados.

Para probar una observación después del entrenamiento:

```powershell
python -m src.predict --n 90 --p 42 --k 43 --temperature 20.9 --humidity 82 --ph 6.5 --rainfall 202
```

Los resultados se guardan en `outputs/`; los modelos serializados quedan en `models/`.

## Módulos obligatorios

1. **Aprendizaje automático:** pipelines reproducibles con imputación, escalado cuando corresponde y comparación de SVM/Random Forest.
2. **Conocimiento e incertidumbre:** sistema de inferencia difusa basado en confianza predictiva y novedad respecto al dominio de entrenamiento. Produce recomendación prioritaria, revisión o abstención.
3. **Búsqueda y optimización:** algoritmo genético implementado en el proyecto para selección de características con fitness basado en F1 macro mediante validación cruzada.

## Estructura

```text
TC_IA_Agricultura/
├── data/                 # Coloque aquí el CSV descargado
├── defensa/              # Guion y estructura de exposición de 15 minutos
├── docs/                 # Informe científico en Markdown y PDF
├── models/               # Se crea al entrenar
├── outputs/               # Métricas y figuras creadas al entrenar
├── src/
│   ├── fuzzy_decision.py
│   ├── genetic_selection.py
│   ├── predict.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Reproducibilidad

Se fija semilla aleatoria en particiones, modelos y búsqueda genética. Se recomienda registrar la versión del CSV y compartirla junto al código únicamente si su licencia y condiciones permiten redistribuirla. No se deben reportar como resultados finales cifras de ejecución que no hayan sido producidas por el equipo.

## Declaración de IA generativa

Adapte esta declaración a lo que realmente ocurra: “Se utilizó [herramienta] para [propósito concreto: organización inicial, sugerencias de código, revisión lingüística]. El equipo verificó, ejecutó y comprendió el código y asume responsabilidad completa por el contenido y los resultados”. Elimine cualquier herramienta que no se haya usado.
