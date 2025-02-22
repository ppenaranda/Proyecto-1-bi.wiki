
## **Sección 1: Documentación del Proceso de Aprendizaje Automático**  
### **CanvasML**

![ML CANVAS](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/images/ML%20CANVAS.png)
---

## Sección 2: Entendimiento y Preparación de Datos
### Análisis Exploratorio
- Distribución de clases: 60% fake news (0), 40% verdaderas (1).
- Código: [Enlace al Jupyter Notebook].

### Preprocesamiento
- Eliminación de stopwords: "de", "y", "el".
- Transformación de números: "2024" → "dos mil veinticuatro".

## Sección 3: Modelado
### Algoritmos Implementados
1. **Regresión Logística** (Estudiante A): Optimizado con `max_iter=1000`.
3. **Naive Baytes** (Estudiante A).
2. **Random Forest** (Estudiante B): 100 árboles, `random_state=42`.

### Métricas
![Comparación de Modelos](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/images/comparacionModelos.png)


Modelo | Accuracy | Precision (Clase 0) | Recall (Clase 1) | F1-Score (Macro)
-- | -- | -- | -- | --
Regresión Logística | 0.899 | 0.941 | 0.963 | 0.894
Naive Bayes | 0.863 | 0.956 | 0.977 | 0.852
Random Forest | 0.927 | 0.945 | 0.962 | 0.925


## Sección 4: Resultados
### Archivo de Predicciones
- Descargar: [fake_news_test_predicted.csv](enlace).
- F1-Score del modelo: 92.5%.
