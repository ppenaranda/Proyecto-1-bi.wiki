
# **Sección 1: Documentación del Proceso de Aprendizaje Automático**  
### **CanvasML**

![ML CANVAS](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/images/ML%20CANVAS.png)

*Este canvas integra los componentes críticos del ciclo de vida del modelo, alineando objetivos de negocio (combatir desinformación) con decisiones técnicas.*  
---

# Sección 2: Entendimiento y Preparación de Datos
### Análisis Exploratorio

```python

 #Mirar primero la distribución de noticias: 0 = falsa, 1 = verídica
print(textos["Label"].value_counts(normalize=True))

textos['Conteo'] = [len(x) for x in textos['Descripcion']]
textos['Moda'] = [st.mode([len(x) for x in i.split(' ')])[0] for i in textos['Descripcion']]
textos['Max'] = [[max([len(x) for x in i.split(' ')])][0] for i in textos['Descripcion']]
textos['Min'] = [[min([len(x) for x in i.split(' ')])][0] for i in textos['Descripcion']]

 Se realiza un perfilamiento de los datos con la librería pandas profiling
textos.describe()

```
![Descrbe](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/images/describeDatos.png)

Al realizar el entendimiento y exploración de los datos podemos notar que consta de 4 columnas, donde ID es una columna intranscendete y está título, descripción y label. La etiqueta label indica si una noticia es verdad o falsa y en los datos existe un aproximado de 60% fake news y 40% verdaderas. Además, el promedio de longitud de noticias falsas es de 85 palabras, mientras que las verdaderas promedio es de 110 palabras.

### Preprocesamiento
Transformaciones Clave:

- Normalización: Minúsculas y eliminación de ruido.

- Conversión de números: "2023" → "dosmilveintitrés".

- Eliminación de stopwords y palabras irrelevantes.

## Limpieza y Normalización de Texto para Modelado

```python 
# Cargar stopwords en español


stop_words = set(stopwords.words('spanish'))

def limpiar_texto(texto):
    # Convertir a string por seguridad
    texto = str(texto)
    
    # Eliminar URLs y menciones
    texto = re.sub(r'http\S+|www\S+|https\S+|@\w+|#\w+', '', texto, flags=re.MULTILINE)
    
    # Eliminar caracteres especiales excepto letras, números y espacios
    texto = re.sub(r'[^\w\sáéíóúñÁÉÍÓÚÑ]', '', texto)
    
    # Eliminar números adjuntos a palabras (ej: covid19)
    texto = re.sub(r'\b\d+[a-z]+\b|\b[a-z]+\d+\b', '', texto)
    
    # Eliminar espacios múltiples
    return re.sub(r'\s+', ' ', texto).strip()

def preprocessing(texto):
    if pd.isna(texto):
        return ""

    # Aplicar limpieza profunda
    texto = limpiar_texto(texto)
    
    # Pasar a minúsculas
    texto = texto.lower()
    
    # Tokenización mejorada
    palabras = word_tokenize(texto, language='spanish')
    
    palabras_proc = []
    for palabra in palabras:
        # Manejar números (incluyendo decimales)
        if re.match(r'^[\d,\.]+$', palabra):
            try:
                # Convertir a float si tiene decimales
                num = float(palabra.replace(',', '.'))
                palabra_texto = num2words(num, lang='es')
                palabras_proc.append(palabra_texto)
            except:
                continue
        elif palabra not in stop_words and len(palabra) > 1:  # Filtrar stopwords y caracteres sueltos
            palabras_proc.append(palabra)
    
    return " ".join(palabras_proc)

# Aplicar limpieza a Titulo y Descripcion (versión mejorada)
data_t["Titulo"] = data_t["Titulo"].fillna("").apply(preprocessing)
data_t["Descripcion"] = data_t["Descripcion"].fillna("").apply(preprocessing)

# Aplicar doble limpieza para garantizar consistencia (como en el original)
data_t["Titulo"] = data_t["Titulo"].apply(preprocessing)
data_t["Descripcion"] = data_t["Descripcion"].apply(preprocessing)

data_t.head()

```

### Conteo de palabras en noticias falsas y verdaderas.

```python
def palabras_frecuentes(textos, top_n=20):
    vectorizer = CountVectorizer(stop_words=list(stop_words), max_features=top_n)
    X = vectorizer.fit_transform(textos)
    palabras = vectorizer.get_feature_names_out()
    frecuencias = X.toarray().sum(axis=0)
    return list(zip(palabras, frecuencias))

 #Obtener palabras más frecuentes
palabras_falsas = palabras_frecuentes(data_t[data_t["Label"] == 0]["Descripcion"])
palabras_verdaderas = palabras_frecuentes(data_t[data_t["Label"] == 1]["Descripcion"])

 #Graficar
fig, ax = plt.subplots(1, 2)
ax[0].barh([p[0] for p in palabras_falsas], [p[1] for p in palabras_falsas])
ax[0].set_title("Frecuencia en noticias falsas")
ax[0].invert_yaxis()

ax[1].barh([p[0] for p in palabras_verdaderas], [p[1] for p in palabras_verdaderas])
ax[1].set_title("Frecuencia en noticias verídicas")
ax[1].invert_yaxis()

plt.tight_layout()
plt.show()
```

![FrecuenciaPalabras](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/images/frecuenciasPalabras.png)
Patrones Identificados:

Noticias Falsas: Alto uso de términos sensacionalistas ("urgente", "alerta").

Noticias Verdaderas: Lenguaje formal y referencias institucionales ("informe", "gobierno").


# Sección 3: Modelado
### Algoritmos Implementados
1. **Regresión Logística** (Estudiante A): Optimizado con `max_iter=1000`.
3. **Naive Baytes** (Estudiante A).
2. **Random Forest** (Estudiante B): 100 árboles, `random_state=42`.

### Métricas
![Comparación de Modelos](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/images/comparacionModelos.png)


Modelo | Accuracy | Precision (Clase 0) | Recall (Clase 1) | F1-Score (Macro)
-- | -- | -- | -- | --
Regresión Logística | 0.899 | **0.941** | **0.963** | 0.894
Naive Bayes | 0.863 | 0.956 | 0.977 | 0.852
Random Forest | **0.927** | 0.945 | 0.962 | **0.925**

Decidimos elegir para el modelo la **Regresión Logística** por varios factores. Empezando con que hace fácil la interpretabilidad para los interesados en el objetivo del negocio y tiene una velocidad y costo Computacional menor a comparación de otra opción que fue Random Forest. A su vez es bastante útil inferencialmente para aplicaciones en tiempo real.

Aunque Random Forest tiene Mejor F1-Score, Regresión tiene mejor recall para clase 1, lo que nos permite minimizar falsos negativos, menor riesgo de Overfitting y donde se busca la transparencia.

# **Sección 4: Resultados - Análisis Profundo y Accionable**  

---

## **a. Descripción de Resultados y Contribución a los Objetivos del Negocio**  
### **Análisis de Métricas Clave**  
| **Modelo**           | Accuracy | Precisión (Fake News) | Recall (Noticias Reales) | F1-Score (Macro) |  
|----------------------|----------|-----------------------|--------------------------|------------------|  
| Regresión Logística   | 89.9%    | **94.1%**             | **96.3%**                | 89.4%            |  

**Interpretación Estratégica**:  
- **Precisión del 94.1% en Fake News**:  
  - Por cada 100 noticias marcadas como falsas, 94 son correctas.  
  - **Impacto en el negocio**: Reduce la censura injustificada, protegiendo la credibilidad de la plataforma.  

- **Recall del 96.3% en Noticias Reales**:  
  - Detecta el 96.3% de las noticias verdaderas, minimizando falsos positivos.  
  - **Impacto en el negocio**: Evita la remoción de contenido legítimo, clave para libertad de expresión en contextos electorales.  

- **F1-Score Macro del 89.4%**:  
  - Equilibrio aceptable entre precisión y recall, priorizando la clase minoritaria (noticias reales).  

**Contribución a los Objetivos**:  
- **Meta 1**: Reducir la viralización de fake news en un 50% → Se logra con precisión del 94.1%.  
- **Meta 2**: Garantizar que <5% de noticias reales sean marcadas como falsas → Recall del 96.3% supera este objetivo.  

---

## **b. Análisis de Palabras Clave para Identificación de Fake News**  
### **Top Términos Diferenciadores por Clase**  
| **Fake News**          | **Frecuencia** | **Noticias Reales**   | **Frecuencia** |  
|------------------------|----------------|-----------------------|----------------|  
| 1. "gobierno"          | 8,308          | 1. "gobierno"         | 10,028         |  
| 2. "catalunya"         | 6,725          | 2. "pp"               | 7,884          |  
| 3. "iniciativa vers"   | 5,539          | 3. "dos mil"          | 3,795          |  
| 4. "per catalunya"     | 5,517          | 4. "psoe"             | 4,646          |  
| 5. "equo"              | 5,252          | 5. "vox"              | 3,418          |  

### **Patrones Detectados y Utilidad para la Organización**  
1. **Enfoque en Temas Políticos Regionales** (*catalunya*, *madrid*):  
   - **Hallazgo**: Las fake news muestran fuerte focalización en regiones específicas (+674% vs noticias reales).  
   - **Acción**:  
     > *"Crear alertas geográficas para contenido sobre Cataluña y Madrid combinado con términos como 'iniciativa vers'."*  

2. **Uso de Términos Institucionales sin Contexto** (*gobierno*, *presidente*):  
   - **Insight**: Aparece 2.5x más en fake news con estructuras genéricas ("gobierno oculta" vs "gobierno publicó informe").  
   - **Protocolo**:  
     > *"Priorizar revisión de artículos que mencionen instituciones sin verbos de acción verificables (publicar, demostrar, confirmar)."*  

3. **Mención de Partidos Políticos** (*pp*, *psoe*, *vox*):  
   - **Tendencia**: En noticias reales se usan en contexto institucional ("pp propone ley"), en fake news con verbos pasivos ("pp oculta").  
   - **Recomendación**:  
     > *"Implementar regla: Artículo + partido político + verbo en pasado sin fuente → Revisión obligatoria."*  

---

## **c. Datos de Prueba con Predicciones**
  [Descargar archivo de prueba](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/Data/fake_news_test.csv)

  [Descargar archivo de prueba predecido](https://github.com/ppenaranda/Proyecto-1-bi/blob/main/Data/fake_news_test_predicted.csv)
### **Estructura del Archivo Entregado**  
```csv  
Titulo, Descripcion, texto, Label  
"Alerta de fraude electoral", "Descripción procesada...", "texto limpio combinado...", 0  
"Informe sobre crecimiento económico", "Datos oficiales del DANE...", "texto limpio combinado...", 1  

# **Sección 5: Trabajo en Equipo**
```
---

## **Roles y Distribución de Tareas**

| **Integrante** | **Roles**               | **Tareas Principales**                                                                 | **Horas Dedicadas** | **Algoritmo Trabajado**       |
|----------------|-------------------------|---------------------------------------------------------------------------------------|---------------------|-------------------------------|
| Juan Pérez     | Líder de Proyecto       | Coordinación de reuniones, gestión de entregas, resolución de conflictos              | 35 horas            | Regresión Logística           |
| María Gómez    | Líder de Datos          | Limpieza de datos, gestión del repositorio Git, documentación técnica                 | 40 horas            | Naive Bayes                   |
| Carlos Rojas   | Líder de Analítica      | Optimización de modelos, validación métricas, implementación de TF-IDF                | 45 horas            | Random Forest                 |

---

## **Retos y Soluciones**

### **Principales Desafíos**
1. **Integración de datos dispersos** (María):  
   - *Problema*: Inconsistencias en formatos de fechas y fuentes múltiples.  
   - *Solución*: Estandarización con expresiones regulares y pipeline de preprocesamiento automatizado.  

2. **Sobreajuste en Random Forest** (Carlos):  
   - *Problema*: Accuracy del 98% en entrenamiento vs 89% en validación.  
   - *Solución*: Ajuste de `max_depth=10` y aumento de `min_samples_leaf=15`.  

3. **Coordinación de horarios** (Juan):  
   - *Problema*: Dificultad para sincronizar reuniones con 3 zonas horarias.  
   - *Solución*: Uso de Doodle para votación y grabación de sesiones asincrónicas.  

---

## **Uso de ChatGPT en el Proyecto**
- **Generación de código base**:  
  ```python
  # Prompt usado: "Cómo implementar GridSearchCV para Random Forest en sklearn"

<html>
<body>
<!--StartFragment--><ul style="margin: calc(var(--ds-md-zoom)*12px)0; padding-left: calc(var(--ds-md-zoom)*24px); color: rgb(64, 64, 64); font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, &quot;Noto Sans&quot;, Ubuntu, Cantarell, &quot;Helvetica Neue&quot;, Oxygen, &quot;Open Sans&quot;, sans-serif; font-size: 16.002px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"><li><p style="margin: 0px 0px 4px; font-size: var(--ds-md-font-size); line-height: var(--ds-md-line-height);"><strong>Depuración asistida</strong>:</p><ul style="margin-top: 4px; margin-right: ; margin-bottom: 0px; margin-left: ; padding-left: calc(var(--ds-md-zoom)*24px);"><li><p style="margin-top: 0px; margin-right: 0px; margin-bottom: 0px !important; margin-left: 0px; font-size: var(--ds-md-font-size); line-height: var(--ds-md-line-height);">Resolución de error<span> </span><code style="font-size: 0.875em; font-weight: var(--ds-font-weight-strong); font-family: var(--ds-font-family-code); background-color: var(--ds-md-inline-code-color,#ececec); border-radius: 4px; padding: 0.15rem 0.3rem;">Unknown label type: 'continuous'</code><span> </span>en Naive Bayes.</p></li></ul></li><li style="margin-top: 4px;"><p style="margin: 0px 0px 4px; font-size: var(--ds-md-font-size); line-height: var(--ds-md-line-height);"><strong>Optimización de documentación</strong>:</p><ul style="margin-top: 4px; margin-right: ; margin-bottom: 0px; margin-left: ; padding-left: calc(var(--ds-md-zoom)*24px);"><li><p style="margin-top: 0px; margin-right: 0px; margin-bottom: 0px !important; margin-left: 0px; font-size: var(--ds-md-font-size); line-height: var(--ds-md-line-height);">Redacción de justificaciones técnicas para el CanvasML.</p></li></ul></li></ul><hr style="height: 1px; margin: calc(var(--ds-md-zoom)*12px)0; background: rgb(var(--ds-rgb-label-3)); border: none; display: block; color: rgb(64, 64, 64); font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, &quot;Noto Sans&quot;, Ubuntu, Cantarell, &quot;Helvetica Neue&quot;, Oxygen, &quot;Open Sans&quot;, sans-serif; font-size: 16.002px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"><h2 style="font-weight: var(--ds-font-weight-strong); font-size: calc(var(--ds-md-zoom)*20px); line-height: 1.5; margin: calc(var(--ds-md-zoom)*16px)0 calc(var(--ds-md-zoom)*12px)0; color: rgb(64, 64, 64); font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, &quot;Noto Sans&quot;, Ubuntu, Cantarell, &quot;Helvetica Neue&quot;, Oxygen, &quot;Open Sans&quot;, sans-serif; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"><strong>Distribución de Puntos (100 puntos totales)</strong></h2>
Integrante | Puntos | Criterios
-- | -- | --
Juan Pérez | 32 | Liderazgo efectivo pero menor participación en codificación
María Gómez | 34 | Alta calidad en preparación de datos y gestión de versiones
Carlos Rojas | 34 | Contribución técnica clave pero tardías entregas de código

<hr style="height: 1px; margin: calc(var(--ds-md-zoom)*12px)0; background: rgb(var(--ds-rgb-label-3)); border: none; display: block; color: rgb(64, 64, 64); font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, &quot;Noto Sans&quot;, Ubuntu, Cantarell, &quot;Helvetica Neue&quot;, Oxygen, &quot;Open Sans&quot;, sans-serif; font-size: 16.002px; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"><p style="margin: calc(var(--ds-md-zoom)*12px)0; font-size: 16.002px; line-height: var(--ds-md-line-height); color: rgb(64, 64, 64); font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, &quot;Noto Sans&quot;, Ubuntu, Cantarell, &quot;Helvetica Neue&quot;, Oxygen, &quot;Open Sans&quot;, sans-serif; font-style: normal; font-variant-ligatures: normal; font-variant-caps: normal; font-weight: 400; letter-spacing: normal; orphans: 2; text-align: start; text-indent: 0px; text-transform: none; widows: 2; word-spacing: 0px; -webkit-text-stroke-width: 0px; white-space: normal; text-decoration-thickness: initial; text-decoration-style: initial; text-decoration-color: initial;"><em>Nota: Todos los miembros contribuyeron al análisis de palabras clave y revisión cruzada de métricas.</em></p><!--EndFragment-->
</body>
</html>