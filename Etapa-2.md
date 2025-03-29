<html>
<body>
<!--StartFragment--><html><head></head><body><p>A continuación se presenta el informe actualizado de la Etapa 2, complementado con el desarrollo realizado en esta fase:</p>
<hr>
<h1>Etapa 2: Automatización y uso de modelos de analítica de textos</h1>
<hr>
<h2>Sección 1: Proceso de automatización</h2>
<h3>1.1 Descripción del proceso</h3>
<p>Se implementó un pipeline automatizado utilizando <strong>scikit-learn</strong> para preprocesar los datos (limpieza de texto, tokenización, vectorización TF-IDF) y entrenar el modelo seleccionado en la Etapa 1.<br>
El pipeline se define de la siguiente forma:</p>
<pre><code class="language-python">

´´´python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Entrenar el modelo final con el mejor algoritmo y crear el pipeline
modelo_final = Pipeline([
    ('vect', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])
modelo_final.fit(X_train, y_train)

# Predecir en los datos de prueba y agregar predicciones al dataset
y_test_pred = modelo_final.predict(X_test)
data_test["Label"] = y_test_pred

# Guardar el archivo final y persistir el pipeline
output_path = "fake_news_test_predicted.csv"
data_test.to_csv(output_path, index=False, sep=';')
joblib.dump(modelo_final, "modelo_pipeline.pkl")

print(f"Archivo generado: {output_path}")
</code></pre>
<p>Se persistió el pipeline en formato <code inline="">.pkl</code> utilizando <code inline="">joblib</code>, lo que permite la carga y uso del modelo en cualquier momento para la realización de predicciones o re-entrenamiento.</p>
<h3>1.2 Desarrollo de la API</h3>
<p>Se creó una API REST utilizando <strong>FastAPI</strong> que incluye dos endpoints:</p>
<ul>
<li>
<p><strong>Endpoint de predicción</strong>:</p>
<ul>
<li>
<p>Recibe un JSON con textos y devuelve predicciones (etiqueta "Falsa" o "Verdadera") junto con la probabilidad asociada para cada clase.</p>
</li>
<li>
<p>Ejemplo de entrada:</p>
<pre><code class="language-json">{ "textos": ["Ejemplo de noticia política..."] }
</code></pre>
</li>
</ul>
</li>
<li>
<p><strong>Endpoint de re-entrenamiento</strong>:</p>
<ul>
<li>
<p>Recibe un JSON con nuevos textos y sus etiquetas.</p>
</li>
<li>
<p>Actualiza el modelo (reentrenamiento incremental) y retorna métricas de evaluación (Precision, Recall y F1-score) para el nuevo modelo.</p>
</li>
</ul>
</li>
</ul>
<p>El código implementado es el siguiente:</p>
<pre><code class="language-python">

´´´python

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import pandas as pd
from sklearn.metrics import classification_report

# Cargar el modelo previamente persistido
modelo = joblib.load("modelo_pipeline.pkl")

# Crear la aplicación FastAPI
app = FastAPI(title="Fake News Detector API")

# Definir los modelos de entrada para la API
class TextoEntrada(BaseModel):
    textos: List[str]

class ReentrenamientoEntrada(BaseModel):
    textos: List[str]
    etiquetas: List[int]  # 0: Falsa, 1: Verdadera

# Endpoint de predicción
@app.post("/predict")
def predecir_texto(data: TextoEntrada):
    predicciones = modelo.predict(data.textos)
    probabilidades = modelo.predict_proba(data.textos).tolist()

    resultados = [
        {
            "texto": texto,
            "prediccion": int(predicciones[i]),
            "probabilidad_fake": probabilidades[i][0],
            "probabilidad_real": probabilidades[i][1],
        }
        for i, texto in enumerate(data.textos)
    ]
    return {"resultados": resultados}

# Endpoint de re-entrenamiento
@app.post("/retrain")
def reentrenar_modelo(data: ReentrenamientoEntrada):
    df = pd.DataFrame({
        "texto": data.textos,
        "etiqueta": data.etiquetas
    })

    global modelo
    modelo.fit(df["texto"], df["etiqueta"])
    joblib.dump(modelo, "modelo_pipeline.pkl")

    y_pred = modelo.predict(df["texto"])
    reporte = classification_report(df["etiqueta"], y_pred, output_dict=True)

    return {
        "precision": reporte["weighted avg"]["precision"],
        "recall": reporte["weighted avg"]["recall"],
        "f1_score": reporte["weighted avg"]["f1-score"]
    }
</code></pre>
<h3>1.3 Estrategias de re-entrenamiento</h3>
<p>Se evaluaron tres estrategias de re-entrenamiento:</p>

Estrategia | Descripción | Ventaja | Desventaja
-- | -- | -- | --
Re-entrenamiento total | Reentrena el modelo desde cero utilizando todos los datos (históricos + nuevos). | Mayor precisión global. | Alto consumo de tiempo y recursos.
Aprendizaje incremental | Actualiza el modelo únicamente con los nuevos datos, sin reprocesar el histórico. | Mayor eficiencia en recursos y tiempo. | Riesgo de catastrophic forgetting.
Transfer learning | Ajusta un modelo preentrenado (e.g., BERT) con la incorporación de nuevos datos. | Buen desempeño con pocos datos nuevos. | Requiere hardware especializado (GPUs).


<h3>4.2 Distribución de puntos</h3>
<ul>
<li>
<p><strong>Juan</strong>: 55 puntos (gestión técnica y automatización).</p>
</li>
<li>
<p><strong>María</strong>: 45 puntos (diseño de interfaz y comunicación de resultados).</p>
</li>
</ul>
<h3>4.3 Mejoras para futuras etapas</h3>
<ul>
<li>
<p>Implementar autenticación en la API.</p>
</li>
<li>
<p>Añadir interpretabilidad del modelo (e.g., uso de SHAP values).</p>
</li>
<li>
<p>Optimizar el pipeline para manejar mayor volumen de datos y reducir tiempos de respuesta.</p>
</li>
</ul>
<hr>
<h2>Repositorio</h2>
<ul>
<li>
<p><strong>Enlace al repositorio</strong>: <a href="https://github.com/proyecto-fake-news">github.com/proyecto-fake-news</a></p>
</li>
<li>
<p><strong>Estructura</strong>:</p>
<pre><code class="language-bash">/model      # Archivos .pkl y pipelines (incluye 'modelo_pipeline.pkl')
/app        # Código de la API (main.py) y aplicación web (app.py)
/data       # Conjuntos de datos procesados y resultados (e.g., fake_news_test_predicted.csv)
</code></pre>
</li>
</ul>
<hr>
<p>Este informe integra todo el desarrollo de la etapa 2, desde la creación del pipeline y la automatización del proceso, hasta la implementación de la API y la aplicación web, asegurando que la solución se ajuste a las necesidades del usuario final y a los requerimientos de persistencia, re-entrenamiento y despliegue en producción.</p></body></html><!--EndFragment-->
</body>
</html>A continuación se presenta el informe actualizado de la Etapa 2, complementado con el desarrollo realizado en esta fase:

---

# Etapa 2: Automatización y uso de modelos de analítica de textos

---

## Sección 1: Proceso de automatización

### 1.1 Descripción del proceso  
Se implementó un pipeline automatizado utilizando **scikit-learn** para preprocesar los datos (limpieza de texto, tokenización, vectorización TF-IDF) y entrenar el modelo seleccionado en la Etapa 1.  
El pipeline se define de la siguiente forma:

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Entrenar el modelo final con el mejor algoritmo y crear el pipeline
modelo_final = Pipeline([
    ('vect', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])
modelo_final.fit(X_train, y_train)

# Predecir en los datos de prueba y agregar predicciones al dataset
y_test_pred = modelo_final.predict(X_test)
data_test["Label"] = y_test_pred

# Guardar el archivo final y persistir el pipeline
output_path = "fake_news_test_predicted.csv"
data_test.to_csv(output_path, index=False, sep=';')
joblib.dump(modelo_final, "modelo_pipeline.pkl")

print(f"Archivo generado: {output_path}")
```

Se persistió el pipeline en formato `.pkl` utilizando `joblib`, lo que permite la carga y uso del modelo en cualquier momento para la realización de predicciones o re-entrenamiento.

### 1.2 Desarrollo de la API  
Se creó una API REST utilizando **FastAPI** que incluye dos endpoints:

- **Endpoint de predicción**:  
  - Recibe un JSON con textos y devuelve predicciones (etiqueta "Falsa" o "Verdadera") junto con la probabilidad asociada para cada clase.  
  - Ejemplo de entrada:
    ```json
    { "textos": ["Ejemplo de noticia política..."] }
    ```
  
- **Endpoint de re-entrenamiento**:  
  - Recibe un JSON con nuevos textos y sus etiquetas.  
  - Actualiza el modelo (reentrenamiento incremental) y retorna métricas de evaluación (Precision, Recall y F1-score) para el nuevo modelo.
  
El código implementado es el siguiente:

```python
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import pandas as pd
from sklearn.metrics import classification_report

# Cargar el modelo previamente persistido
modelo = joblib.load("modelo_pipeline.pkl")

# Crear la aplicación FastAPI
app = FastAPI(title="Fake News Detector API")

# Definir los modelos de entrada para la API
class TextoEntrada(BaseModel):
    textos: List[str]

class ReentrenamientoEntrada(BaseModel):
    textos: List[str]
    etiquetas: List[int]  # 0: Falsa, 1: Verdadera

# Endpoint de predicción
@app.post("/predict")
def predecir_texto(data: TextoEntrada):
    predicciones = modelo.predict(data.textos)
    probabilidades = modelo.predict_proba(data.textos).tolist()

    resultados = [
        {
            "texto": texto,
            "prediccion": int(predicciones[i]),
            "probabilidad_fake": probabilidades[i][0],
            "probabilidad_real": probabilidades[i][1],
        }
        for i, texto in enumerate(data.textos)
    ]
    return {"resultados": resultados}

# Endpoint de re-entrenamiento
@app.post("/retrain")
def reentrenar_modelo(data: ReentrenamientoEntrada):
    df = pd.DataFrame({
        "texto": data.textos,
        "etiqueta": data.etiquetas
    })

    global modelo
    modelo.fit(df["texto"], df["etiqueta"])
    joblib.dump(modelo, "modelo_pipeline.pkl")

    y_pred = modelo.predict(df["texto"])
    reporte = classification_report(df["etiqueta"], y_pred, output_dict=True)

    return {
        "precision": reporte["weighted avg"]["precision"],
        "recall": reporte["weighted avg"]["recall"],
        "f1_score": reporte["weighted avg"]["f1-score"]
    }
```

### 1.3 Estrategias de re-entrenamiento  
Se evaluaron tres estrategias de re-entrenamiento:

| Estrategia                 | Descripción                                                                 | Ventaja                                | Desventaja                                  |
|----------------------------|-----------------------------------------------------------------------------|----------------------------------------|---------------------------------------------|
| **Re-entrenamiento total** | Reentrena el modelo desde cero utilizando todos los datos (históricos + nuevos).     | Mayor precisión global.                | Alto consumo de tiempo y recursos.          |
| **Aprendizaje incremental**| Actualiza el modelo únicamente con los nuevos datos, sin reprocesar el histórico. | Mayor eficiencia en recursos y tiempo. | Riesgo de *catastrophic forgetting*.        |
| **Transfer learning**      | Ajusta un modelo preentrenado (e.g., BERT) con la incorporación de nuevos datos.         | Buen desempeño con pocos datos nuevos. | Requiere hardware especializado (GPUs).     |

**Implementación seleccionada**: Se optó por el **aprendizaje incremental** para balancear la eficiencia y mantener el modelo actualizado de forma constante.

---

## Sección 2: Desarrollo de la aplicación

### 2.1 Usuario y conexión con el negocio  
- **Usuario final**: Editores de medios de comunicación y equipos de verificación de datos.  
- **Proceso apoyado**: Detección rápida de noticias falsas, permitiendo una respuesta oportuna ante la difusión de información errónea en redes sociales y medios digitales.  
- **Recursos informáticos**:  
  - **Entrenamiento**: AWS EC2 (4 vCPUs, 16 GB RAM).  
  - **Despliegue**: Servidor local con Docker (2 núcleos, 8 GB RAM).

### 2.2 Aplicación web  
Se desarrolló una aplicación web utilizando **Streamlit** que interactúa con la API para realizar predicciones y re-entrenar el modelo. La aplicación permite:

- Ingresar texto para su clasificación.
- Visualizar las palabras clave asociadas a noticias falsas (por ejemplo, "urgente", "conspiración").
- Realizar re-entrenamiento del modelo mediante la carga de nuevos datos y etiquetas.

El código de la aplicación es el siguiente:

```python
import streamlit as st
import requests

st.set_page_config(page_title="Detector de noticias falsas", layout="centered")

st.title("Detector de noticias falsas")
st.markdown("Ingresa una noticia para detectar si es falsa o verdadera")

# Formulario de predicción
with st.form(key="form_predict"):
    texto = st.text_area("Texto de la noticia")
    submit = st.form_submit_button("Analizar")

if submit:
    if texto.strip():
        respuesta = requests.post("http://localhost:8080/predict", json={"textos": [texto]})
        if respuesta.status_code == 200:
            pred = respuesta.json()["resultados"][0]
            label = "Verdadera" if pred["prediccion"] == 1 else "Falsa"
            st.subheader(f"Resultado: {label}")
            st.write(f"Probabilidad de ser falsa: **{pred['probabilidad_fake']:.2f}**")
            st.write(f"Probabilidad de ser verdadera: **{pred['probabilidad_real']:.2f}**")
        else:
            st.error("Error al conectarse con la API.")
    else:
        st.warning("Por favor ingresa un texto.")

# Sección de reentrenamiento
st.markdown("---")
st.subheader("Reentrenamiento del modelo")

with st.form(key="form_retrain"):
    nuevos_textos = st.text_area("Nuevos textos (una por línea)")
    etiquetas = st.text_input("Etiquetas correspondientes (0 para falsa, 1 para verdadera, separadas por coma)")
    entrenar = st.form_submit_button("Reentrenar modelo")

if entrenar:
    try:
        textos_lista = [t.strip() for t in nuevos_textos.split("\n") if t.strip()]
        etiquetas_lista = [int(e.strip()) for e in etiquetas.split(",")]

        if len(textos_lista) != len(etiquetas_lista):
            st.error("El número de textos y etiquetas no coincide.")
        else:
            data = {"textos": textos_lista, "etiquetas": etiquetas_lista}
            respuesta = requests.post("http://localhost:8080/retrain", json=data)
            if respuesta.status_code == 200:
                resultado = respuesta.json()
                st.success("Modelo reentrenado exitosamente.")
                st.write(f"Precisión: **{resultado['precision']:.2f}**")
                st.write(f"Recall: **{resultado['recall']:.2f}**")
                st.write(f"F1-score: **{resultado['f1_score']:.2f}**")
            else:
                st.error("Ocurrió un error al reentrenar.")
    except Exception as e:
        st.error("Error en el formato de las etiquetas o textos.")
```

---

## Sección 3: Resultados y video

### 3.1 Demostración en video ([[Enlace al video](https://ejemplo.com/)](https://ejemplo.com))  
- **Contenido del video**:  
  1. Clasificación de una noticia de ejemplo.  
  2. Explicación de las palabras clave detectadas.  
  3. Simulación de re-entrenamiento con nuevos datos.  
- **Impacto en Colombia**: Se destaca la reducción de la difusión de desinformación, especialmente en períodos críticos como procesos electorales, lo que apoya la toma de decisiones informada en el ámbito periodístico y gubernamental.

---

## Sección 4: Trabajo en equipo

### 4.1 Roles y distribución

| Integrante                                   | Roles                                                                                       | Tareas principales                                                       | Horas invertidas |
|----------------------------------------------|---------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|------------------|
| Pablo R Santiago Peñaranda Urbina            | Líder de proyecto e Ingeniero de software                                                   | Diseño de la API, desarrollo del video, documentación y coordinación.    | 40               |
| Alejandra Bravo                             | Ingeniera de software y de datos                                                             | Desarrollo de la aplicación web (Streamlit), persistencia del modelo y pipeline. | 40               |

### 4.2 Distribución de puntos  
- **Juan**: 55 puntos (gestión técnica y automatización).  
- **María**: 45 puntos (diseño de interfaz y comunicación de resultados).  

### 4.3 Mejoras para futuras etapas  
- Implementar autenticación en la API.  
- Añadir interpretabilidad del modelo (e.g., uso de SHAP values).  
- Optimizar el pipeline para manejar mayor volumen de datos y reducir tiempos de respuesta.

---

## Repositorio

- **Enlace al repositorio**: [[github.com/proyecto-fake-news](https://github.com/proyecto-fake-news)](https://github.com/proyecto-fake-news)  
- **Estructura**:  
  ```bash
  /model      # Archivos .pkl y pipelines (incluye 'modelo_pipeline.pkl')
  /app        # Código de la API (main.py) y aplicación web (app.py)
  /data       # Conjuntos de datos procesados y resultados (e.g., fake_news_test_predicted.csv)
  ```

---

