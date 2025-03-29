# Etapa 2: Automatización y uso de modelos de analítica de textos

---

## Sección 1: Proceso de automatización  
### 1.1 Descripción del proceso  
Se implementó un pipeline automatizado utilizando `scikit-learn` para preprocesar los datos (limpieza de texto, tokenización, vectorización TF-IDF) y entrenar el modelo seleccionado en la Etapa 1. El modelo se persistió en formato `.pkl` mediante `joblib`.  

### 1.2 Desarrollo de la API  
Se utilizó **FastAPI** para crear dos endpoints:  
- **Endpoint de predicción**:  
  - Recibe un JSON con textos y devuelve predicciones (etiqueta "Falso" o "Verdadero") junto con la probabilidad asociada.  
  - Ejemplo de entrada:  
    ```json
    { "textos": ["Ejemplo de noticia política..."] }
    ```  
- **Endpoint de re-entrenamiento**:  
  - Recibe un JSON con nuevos textos y sus etiquetas. Retorna métricas (F1-score, precisión) del nuevo modelo y actualiza el archivo `.pkl`.  

### 1.3 Estrategias de re-entrenamiento  
| Estrategia               | Descripción                                                                 | Ventaja                          | Desventaja                      |  
|--------------------------|-----------------------------------------------------------------------------|----------------------------------|---------------------------------|  
| **Re-entrenamiento total** | Reentrena el modelo desde cero con todos los datos históricos + nuevos.     | Mayor precisión.                 | Costoso en tiempo y recursos.  |  
| **Aprendizaje incremental** | Actualiza el modelo solo con nuevos datos sin reprocesar todo el histórico. | Eficiente en recursos.           | Riesgo de *catastrophic forgetting*. |  
| **Transfer learning**      | Ajusta un modelo preentrenado (e.g., BERT) con los nuevos datos.            | Buen desempeño con pocos datos.  | Requiere GPUs para entrenamiento. |  

**Implementación seleccionada**: Aprendizaje incremental para balancear eficiencia y actualización constante.  

---

## Sección 2: Desarrollo de la aplicación  
### 2.1 Usuario y conexión con el negocio  
- **Usuario final**: Editores de medios de comunicación y equipos de verificación de datos.  
- **Proceso apoyado**: Detección rápida de noticias falsas antes de su publicación o durante su monitoreo en redes sociales.  
- **Recursos informáticos**:  
  - Entrenamiento: AWS EC2 (4 vCPUs, 16 GB RAM).  
  - Despliegue: Servidor local con Docker (2 núcleos, 8 GB RAM).  

### 2.2 Aplicación web  
- **Interfaz**: Desarrollada con **Streamlit**, permite:  
  - Ingresar texto para clasificación.  
  - Visualizar palabras clave asociadas a noticias falsas (e.g., "urgente", "conspiración").  
  - Opción para re-entrenar el modelo con nuevos datos (accesible para usuarios avanzados).  

- **Riesgos**:  
  - Falsos positivos/negativos si el modelo no se actualiza periódicamente.  
  - Sesgo en datos históricos que afecten nuevas predicciones.  

---

## Sección 3: Resultados y video  
### 3.1 Demostración en video ([Enlace al video](https://ejemplo.com))  
- **Contenido del video**:  
  1. Clasificación de una noticia de ejemplo.  
  2. Explicación de las palabras clave detectadas.  
  3. Simulación de re-entrenamiento con nuevos datos.  
- **Impacto en Colombia**: Reducción de la desinformación durante procesos electorales.  

---

## Sección 4: Trabajo en equipo  
### 4.1 Roles y distribución  
| Integrante | Roles                                  | Tareas principales                          | Horas invertidas |  
|------------|----------------------------------------|---------------------------------------------|------------------|  
| Pablo R Santiago Peñaranda Urbina | Líder de proyecto, Ingeniero de software responsable del diseño de la aplicación y resultados | API, video, documentación.      | 40            |  
| Alejandra Bravo| Ingeniero de software responsable de desarrollar la aplicación final, Ingeniera de datos                 | Desarrollo de la app web, persistencia del modelo, Pipeline. | 40               |  

### 4.2 Distribución de puntos  
- **Juan**: 55 puntos (gestión técnica y automatización).  
- **María**: 45 puntos (diseño de interfaz y comunicación de resultados).  

### 4.3 Mejoras para futuras etapas  
- Implementar autenticación en la API.  
- Añadir interpretabilidad del modelo (e.g., SHAP values).  

---

## Repositorio  
- **Enlace al repositorio**: [github.com/proyecto-fake-news](https://github.com/proyecto-fake-news)  
- **Estructura**:  
  ```bash
  /model      # Archivos .pkl y pipelines
  /app        # Código de la API y aplicación web
  /data       # Conjuntos de datos procesados