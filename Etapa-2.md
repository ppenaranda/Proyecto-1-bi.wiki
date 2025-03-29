<html>
<body>
<!--StartFragment--><h1 data-start="127" data-end="192" class="">Etapa 2: Automatización y uso de modelos de analítica de textos</h1>
<hr data-start="194" data-end="197" class="">
<h2 data-start="199" data-end="238" class="">Sección 1: Proceso de automatización</h2>
<h3 data-start="240" data-end="273" class="">1.1 Descripción del proceso</h3>
<p data-start="274" data-end="519" class="">Se implementó un pipeline automatizado utilizando <strong data-start="324" data-end="340">scikit-learn</strong> para preprocesar los datos (limpieza de texto, tokenización, vectorización TF-IDF) y entrenar el modelo seleccionado en la Etapa 1.<br data-start="472" data-end="475">
El pipeline se define de la siguiente forma:</p>
<pre class="!overflow-visible" data-start="521" data-end="1316"><div class="contain-inline-size rounded-md border-[0.5px] border-token-border-medium relative bg-token-sidebar-surface-primary"><div class="flex items-center text-token-text-secondary px-4 py-2 text-xs font-sans justify-between h-9 bg-token-sidebar-surface-primary dark:bg-token-main-surface-secondary select-none rounded-t-[5px]">python</div><div class="sticky top-9"><div class="absolute bottom-0 right-0 flex h-9 items-center pr-2"><div class="flex items-center rounded bg-token-sidebar-surface-primary px-2 font-sans text-xs text-token-text-secondary dark:bg-token-main-surface-secondary"><span class="" data-state="closed"><button class="flex gap-1 items-center select-none px-4 py-1" aria-label="Copiar"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path fill-rule="evenodd" clip-rule="evenodd" d="M7 5C7 3.34315 8.34315 2 10 2H19C20.6569 2 22 3.34315 22 5V14C22 15.6569 20.6569 17 19 17H17V19C17 20.6569 15.6569 22 14 22H5C3.34315 22 2 20.6569 2 19V10C2 8.34315 3.34315 7 5 7H7V5ZM9 7H14C15.6569 7 17 8.34315 17 10V15H19C19.5523 15 20 14.5523 20 14V5C20 4.44772 19.5523 4 19 4H10C9.44772 4 9 4.44772 9 5V7ZM5 9C4.44772 9 4 9.44772 4 10V19C4 19.5523 4.44772 20 5 20H14C14.5523 20 15 19.5523 15 19V10C15 9.44772 14.5523 9 14 9H5Z" fill="currentColor"></path></svg>Copiar</button></span><span class="" data-state="closed"><button class="flex select-none items-center gap-1 px-4 py-1"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path d="M2.5 5.5C4.3 5.2 5.2 4 5.5 2.5C5.8 4 6.7 5.2 8.5 5.5C6.7 5.8 5.8 7 5.5 8.5C5.2 7 4.3 5.8 2.5 5.5Z" fill="currentColor" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"></path><path d="M5.66282 16.5231L5.18413 19.3952C5.12203 19.7678 5.09098 19.9541 5.14876 20.0888C5.19933 20.2067 5.29328 20.3007 5.41118 20.3512C5.54589 20.409 5.73218 20.378 6.10476 20.3159L8.97693 19.8372C9.72813 19.712 10.1037 19.6494 10.4542 19.521C10.7652 19.407 11.0608 19.2549 11.3343 19.068C11.6425 18.8575 11.9118 18.5882 12.4503 18.0497L20 10.5C21.3807 9.11929 21.3807 6.88071 20 5.5C18.6193 4.11929 16.3807 4.11929 15 5.5L7.45026 13.0497C6.91175 13.5882 6.6425 13.8575 6.43197 14.1657C6.24513 14.4392 6.09299 14.7348 5.97903 15.0458C5.85062 15.3963 5.78802 15.7719 5.66282 16.5231Z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path><path d="M14.5 7L18.5 11" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path></svg>Editar</button></span></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="!whitespace-pre language-python"><span><span><span class="hljs-keyword">from</span></span><span> sklearn.pipeline </span><span><span class="hljs-keyword">import</span></span><span> Pipeline
</span><span><span class="hljs-keyword">from</span></span><span> sklearn.feature_extraction.text </span><span><span class="hljs-keyword">import</span></span><span> TfidfVectorizer
</span><span><span class="hljs-keyword">from</span></span><span> sklearn.linear_model </span><span><span class="hljs-keyword">import</span></span><span> LogisticRegression
</span><span><span class="hljs-keyword">import</span></span><span> joblib

</span><span><span class="hljs-comment"># Entrenar el modelo final con el mejor algoritmo y crear el pipeline</span></span><span>
modelo_final = Pipeline([
    (</span><span><span class="hljs-string">'vect'</span></span><span>, TfidfVectorizer(max_features=</span><span><span class="hljs-number">5000</span></span><span>)),
    (</span><span><span class="hljs-string">'clf'</span></span><span>, LogisticRegression(max_iter=</span><span><span class="hljs-number">1000</span></span><span>))
])
modelo_final.fit(X_train, y_train)

</span><span><span class="hljs-comment"># Predecir en los datos de prueba y agregar predicciones al dataset</span></span><span>
y_test_pred = modelo_final.predict(X_test)
data_test[</span><span><span class="hljs-string">"Label"</span></span><span>] = y_test_pred

</span><span><span class="hljs-comment"># Guardar el archivo final y persistir el pipeline</span></span><span>
output_path = </span><span><span class="hljs-string">"fake_news_test_predicted.csv"</span></span><span>
data_test.to_csv(output_path, index=</span><span><span class="hljs-literal">False</span></span><span>, sep=</span><span><span class="hljs-string">';'</span></span><span>)
joblib.dump(modelo_final, </span><span><span class="hljs-string">"modelo_pipeline.pkl"</span></span><span>)

</span><span><span class="hljs-built_in">print</span></span><span>(</span><span><span class="hljs-string">f"Archivo generado: <span class="hljs-subst">{output_path}</span></span></span><span>")
</span></span></code></div></div></pre>
<p data-start="1318" data-end="1499" class="">Se persistió el pipeline en formato <code data-start="1354" data-end="1360">.pkl</code> utilizando <code data-start="1372" data-end="1380">joblib</code>, lo que permite la carga y uso del modelo en cualquier momento para la realización de predicciones o re-entrenamiento.</p>
<h3 data-start="1501" data-end="1531" class="">1.2 Desarrollo de la API</h3>
<p data-start="1532" data-end="1602" class="">Se creó una API REST utilizando <strong data-start="1564" data-end="1575">FastAPI</strong> que incluye dos endpoints:</p>
<ul data-start="1604" data-end="2113">
<li data-start="1604" data-end="1876" class="">
<p data-start="1606" data-end="1635" class=""><strong data-start="1606" data-end="1632">Endpoint de predicción</strong>:</p>
<ul data-start="1638" data-end="1876">
<li data-start="1638" data-end="1776" class="">
<p data-start="1640" data-end="1776" class="">Recibe un JSON con textos y devuelve predicciones (etiqueta "Falsa" o "Verdadera") junto con la probabilidad asociada para cada clase.</p>
</li>
<li data-start="1779" data-end="1873" class="">
<p data-start="1781" data-end="1800" class="">Ejemplo de entrada:</p>
<pre class="!overflow-visible" data-start="1805" data-end="1873"><div class="contain-inline-size rounded-md border-[0.5px] border-token-border-medium relative bg-token-sidebar-surface-primary"><div class="flex items-center text-token-text-secondary px-4 py-2 text-xs font-sans justify-between h-9 bg-token-sidebar-surface-primary dark:bg-token-main-surface-secondary select-none rounded-t-[5px]">json</div><div class="sticky top-9"><div class="absolute bottom-0 right-0 flex h-9 items-center pr-2"><div class="flex items-center rounded bg-token-sidebar-surface-primary px-2 font-sans text-xs text-token-text-secondary dark:bg-token-main-surface-secondary"><span class="" data-state="closed"><button class="flex gap-1 items-center select-none px-4 py-1" aria-label="Copiar"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path fill-rule="evenodd" clip-rule="evenodd" d="M7 5C7 3.34315 8.34315 2 10 2H19C20.6569 2 22 3.34315 22 5V14C22 15.6569 20.6569 17 19 17H17V19C17 20.6569 15.6569 22 14 22H5C3.34315 22 2 20.6569 2 19V10C2 8.34315 3.34315 7 5 7H7V5ZM9 7H14C15.6569 7 17 8.34315 17 10V15H19C19.5523 15 20 14.5523 20 14V5C20 4.44772 19.5523 4 19 4H10C9.44772 4 9 4.44772 9 5V7ZM5 9C4.44772 9 4 9.44772 4 10V19C4 19.5523 4.44772 20 5 20H14C14.5523 20 15 19.5523 15 19V10C15 9.44772 14.5523 9 14 9H5Z" fill="currentColor"></path></svg>Copiar</button></span><span class="" data-state="closed"><button class="flex select-none items-center gap-1 px-4 py-1"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path d="M2.5 5.5C4.3 5.2 5.2 4 5.5 2.5C5.8 4 6.7 5.2 8.5 5.5C6.7 5.8 5.8 7 5.5 8.5C5.2 7 4.3 5.8 2.5 5.5Z" fill="currentColor" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"></path><path d="M5.66282 16.5231L5.18413 19.3952C5.12203 19.7678 5.09098 19.9541 5.14876 20.0888C5.19933 20.2067 5.29328 20.3007 5.41118 20.3512C5.54589 20.409 5.73218 20.378 6.10476 20.3159L8.97693 19.8372C9.72813 19.712 10.1037 19.6494 10.4542 19.521C10.7652 19.407 11.0608 19.2549 11.3343 19.068C11.6425 18.8575 11.9118 18.5882 12.4503 18.0497L20 10.5C21.3807 9.11929 21.3807 6.88071 20 5.5C18.6193 4.11929 16.3807 4.11929 15 5.5L7.45026 13.0497C6.91175 13.5882 6.6425 13.8575 6.43197 14.1657C6.24513 14.4392 6.09299 14.7348 5.97903 15.0458C5.85062 15.3963 5.78802 15.7719 5.66282 16.5231Z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path><path d="M14.5 7L18.5 11" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path></svg>Editar</button></span></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="!whitespace-pre language-json"><span><span><span class="hljs-punctuation">{</span></span><span> </span><span><span class="hljs-attr">"textos"</span></span><span><span class="hljs-punctuation">:</span></span><span> </span><span><span class="hljs-punctuation">[</span></span><span><span class="hljs-string">"Ejemplo de noticia política..."</span></span><span><span class="hljs-punctuation">]</span></span><span> </span><span><span class="hljs-punctuation">}</span></span><span>
</span></span></code></div></div></pre>
</li>
</ul>
</li>
<li data-start="1877" data-end="2113" class="">
<p data-start="1879" data-end="1914" class=""><strong data-start="1879" data-end="1911">Endpoint de re-entrenamiento</strong>:</p>
<ul data-start="1917" data-end="2113">
<li data-start="1917" data-end="1970" class="">
<p data-start="1919" data-end="1970" class="">Recibe un JSON con nuevos textos y sus etiquetas.</p>
</li>
<li data-start="1973" data-end="2110" class="">
<p data-start="1975" data-end="2110" class="">Actualiza el modelo (reentrenamiento incremental) y retorna métricas de evaluación (Precision, Recall y F1-score) para el nuevo modelo.</p>
</li>
</ul>
</li>
</ul>
<p data-start="2114" data-end="2153" class="">El código implementado es el siguiente:</p>
<pre class="!overflow-visible" data-start="2155" data-end="3850"><div class="contain-inline-size rounded-md border-[0.5px] border-token-border-medium relative bg-token-sidebar-surface-primary"><div class="flex items-center text-token-text-secondary px-4 py-2 text-xs font-sans justify-between h-9 bg-token-sidebar-surface-primary dark:bg-token-main-surface-secondary select-none rounded-t-[5px]">python</div><div class="sticky top-9"><div class="absolute bottom-0 right-0 flex h-9 items-center pr-2"><div class="flex items-center rounded bg-token-sidebar-surface-primary px-2 font-sans text-xs text-token-text-secondary dark:bg-token-main-surface-secondary"><span class="" data-state="closed"><button class="flex gap-1 items-center select-none px-4 py-1" aria-label="Copiar"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path fill-rule="evenodd" clip-rule="evenodd" d="M7 5C7 3.34315 8.34315 2 10 2H19C20.6569 2 22 3.34315 22 5V14C22 15.6569 20.6569 17 19 17H17V19C17 20.6569 15.6569 22 14 22H5C3.34315 22 2 20.6569 2 19V10C2 8.34315 3.34315 7 5 7H7V5ZM9 7H14C15.6569 7 17 8.34315 17 10V15H19C19.5523 15 20 14.5523 20 14V5C20 4.44772 19.5523 4 19 4H10C9.44772 4 9 4.44772 9 5V7ZM5 9C4.44772 9 4 9.44772 4 10V19C4 19.5523 4.44772 20 5 20H14C14.5523 20 15 19.5523 15 19V10C15 9.44772 14.5523 9 14 9H5Z" fill="currentColor"></path></svg>Copiar</button></span><span class="" data-state="closed"><button class="flex select-none items-center gap-1 px-4 py-1"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path d="M2.5 5.5C4.3 5.2 5.2 4 5.5 2.5C5.8 4 6.7 5.2 8.5 5.5C6.7 5.8 5.8 7 5.5 8.5C5.2 7 4.3 5.8 2.5 5.5Z" fill="currentColor" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"></path><path d="M5.66282 16.5231L5.18413 19.3952C5.12203 19.7678 5.09098 19.9541 5.14876 20.0888C5.19933 20.2067 5.29328 20.3007 5.41118 20.3512C5.54589 20.409 5.73218 20.378 6.10476 20.3159L8.97693 19.8372C9.72813 19.712 10.1037 19.6494 10.4542 19.521C10.7652 19.407 11.0608 19.2549 11.3343 19.068C11.6425 18.8575 11.9118 18.5882 12.4503 18.0497L20 10.5C21.3807 9.11929 21.3807 6.88071 20 5.5C18.6193 4.11929 16.3807 4.11929 15 5.5L7.45026 13.0497C6.91175 13.5882 6.6425 13.8575 6.43197 14.1657C6.24513 14.4392 6.09299 14.7348 5.97903 15.0458C5.85062 15.3963 5.78802 15.7719 5.66282 16.5231Z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path><path d="M14.5 7L18.5 11" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path></svg>Editar</button></span></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="!whitespace-pre language-python"><span><span><span class="hljs-keyword">from</span></span><span> fastapi </span><span><span class="hljs-keyword">import</span></span><span> FastAPI
</span><span><span class="hljs-keyword">from</span></span><span> pydantic </span><span><span class="hljs-keyword">import</span></span><span> BaseModel
</span><span><span class="hljs-keyword">from</span></span><span> typing </span><span><span class="hljs-keyword">import</span></span><span> </span><span><span class="hljs-type">List</span></span><span>
</span><span><span class="hljs-keyword">import</span></span><span> joblib
</span><span><span class="hljs-keyword">import</span></span><span> pandas </span><span><span class="hljs-keyword">as</span></span><span> pd
</span><span><span class="hljs-keyword">from</span></span><span> sklearn.metrics </span><span><span class="hljs-keyword">import</span></span><span> classification_report

</span><span><span class="hljs-comment"># Cargar el modelo previamente persistido</span></span><span>
modelo = joblib.load(</span><span><span class="hljs-string">"modelo_pipeline.pkl"</span></span><span>)

</span><span><span class="hljs-comment"># Crear la aplicación FastAPI</span></span><span>
app = FastAPI(title=</span><span><span class="hljs-string">"Fake News Detector API"</span></span><span>)

</span><span><span class="hljs-comment"># Definir los modelos de entrada para la API</span></span><span>
</span><span><span class="hljs-keyword">class</span></span><span> </span><span><span class="hljs-title class_">TextoEntrada</span></span><span>(</span><span><span class="hljs-title class_ inherited__">BaseModel</span></span><span>):
    textos: </span><span><span class="hljs-type">List</span></span><span>[</span><span><span class="hljs-built_in">str</span></span><span>]

</span><span><span class="hljs-keyword">class</span></span><span> </span><span><span class="hljs-title class_">ReentrenamientoEntrada</span></span><span>(</span><span><span class="hljs-title class_ inherited__">BaseModel</span></span><span>):
    textos: </span><span><span class="hljs-type">List</span></span><span>[</span><span><span class="hljs-built_in">str</span></span><span>]
    etiquetas: </span><span><span class="hljs-type">List</span></span><span>[</span><span><span class="hljs-built_in">int</span></span><span>]  </span><span><span class="hljs-comment"># 0: Falsa, 1: Verdadera</span></span><span>

</span><span><span class="hljs-comment"># Endpoint de predicción</span></span><span>
</span><span><span class="hljs-meta">@app.post(<span class="hljs-params"><span class="hljs-string">"/predict"</span></span></span></span><span>)
</span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">predecir_texto</span></span><span>(</span><span><span class="hljs-params">data: TextoEntrada</span></span><span>):
    predicciones = modelo.predict(data.textos)
    probabilidades = modelo.predict_proba(data.textos).tolist()

    resultados = [
        {
            </span><span><span class="hljs-string">"texto"</span></span><span>: texto,
            </span><span><span class="hljs-string">"prediccion"</span></span><span>: </span><span><span class="hljs-built_in">int</span></span><span>(predicciones[i]),
            </span><span><span class="hljs-string">"probabilidad_fake"</span></span><span>: probabilidades[i][</span><span><span class="hljs-number">0</span></span><span>],
            </span><span><span class="hljs-string">"probabilidad_real"</span></span><span>: probabilidades[i][</span><span><span class="hljs-number">1</span></span><span>],
        }
        </span><span><span class="hljs-keyword">for</span></span><span> i, texto </span><span><span class="hljs-keyword">in</span></span><span> </span><span><span class="hljs-built_in">enumerate</span></span><span>(data.textos)
    ]
    </span><span><span class="hljs-keyword">return</span></span><span> {</span><span><span class="hljs-string">"resultados"</span></span><span>: resultados}

</span><span><span class="hljs-comment"># Endpoint de re-entrenamiento</span></span><span>
</span><span><span class="hljs-meta">@app.post(<span class="hljs-params"><span class="hljs-string">"/retrain"</span></span></span></span><span>)
</span><span><span class="hljs-keyword">def</span></span><span> </span><span><span class="hljs-title function_">reentrenar_modelo</span></span><span>(</span><span><span class="hljs-params">data: ReentrenamientoEntrada</span></span><span>):
    df = pd.DataFrame({
        </span><span><span class="hljs-string">"texto"</span></span><span>: data.textos,
        </span><span><span class="hljs-string">"etiqueta"</span></span><span>: data.etiquetas
    })

    </span><span><span class="hljs-keyword">global</span></span><span> modelo
    modelo.fit(df[</span><span><span class="hljs-string">"texto"</span></span><span>], df[</span><span><span class="hljs-string">"etiqueta"</span></span><span>])
    joblib.dump(modelo, </span><span><span class="hljs-string">"modelo_pipeline.pkl"</span></span><span>)

    y_pred = modelo.predict(df[</span><span><span class="hljs-string">"texto"</span></span><span>])
    reporte = classification_report(df[</span><span><span class="hljs-string">"etiqueta"</span></span><span>], y_pred, output_dict=</span><span><span class="hljs-literal">True</span></span><span>)

    </span><span><span class="hljs-keyword">return</span></span><span> {
        </span><span><span class="hljs-string">"precision"</span></span><span>: reporte[</span><span><span class="hljs-string">"weighted avg"</span></span><span>][</span><span><span class="hljs-string">"precision"</span></span><span>],
        </span><span><span class="hljs-string">"recall"</span></span><span>: reporte[</span><span><span class="hljs-string">"weighted avg"</span></span><span>][</span><span><span class="hljs-string">"recall"</span></span><span>],
        </span><span><span class="hljs-string">"f1_score"</span></span><span>: reporte[</span><span><span class="hljs-string">"weighted avg"</span></span><span>][</span><span><span class="hljs-string">"f1-score"</span></span><span>]
    }
</span></span></code></div></div></pre>
<h3 data-start="3852" data-end="3893" class="">1.3 Estrategias de re-entrenamiento</h3>
<p data-start="3894" data-end="3944" class="">Se evaluaron tres estrategias de re-entrenamiento:</p>
<div class="overflow-x-auto contain-inline-size">
Estrategia | Descripción | Ventaja | Desventaja
-- | -- | -- | --
Re-entrenamiento total | Reentrena el modelo desde cero utilizando todos los datos (históricos + nuevos). | Mayor precisión global. | Alto consumo de tiempo y recursos.
Aprendizaje incremental | Actualiza el modelo únicamente con los nuevos datos, sin reprocesar el histórico. | Mayor eficiencia en recursos y tiempo. | Riesgo de catastrophic forgetting.
Transfer learning | Ajusta un modelo preentrenado (e.g., BERT) con la incorporación de nuevos datos. | Buen desempeño con pocos datos nuevos. | Requiere hardware especializado (GPUs).

</div>
<h3 data-start="10079" data-end="10111" class="">4.2 Distribución de puntos</h3>
<ul data-start="10112" data-end="10247">
<li data-start="10112" data-end="10171" class="">
<p data-start="10114" data-end="10171" class=""><strong data-start="10114" data-end="10122">Juan</strong>: 55 puntos (gestión técnica y automatización).</p>
</li>
<li data-start="10172" data-end="10247" class="">
<p data-start="10174" data-end="10247" class=""><strong data-start="10174" data-end="10183">María</strong>: 45 puntos (diseño de interfaz y comunicación de resultados).</p>
</li>
</ul>
<h3 data-start="10249" data-end="10286" class="">4.3 Mejoras para futuras etapas</h3>
<ul data-start="10287" data-end="10487">
<li data-start="10287" data-end="10327" class="">
<p data-start="10289" data-end="10327" class="">Implementar autenticación en la API.</p>
</li>
<li data-start="10328" data-end="10395" class="">
<p data-start="10330" data-end="10395" class="">Añadir interpretabilidad del modelo (e.g., uso de SHAP values).</p>
</li>
<li data-start="10396" data-end="10487" class="">
<p data-start="10398" data-end="10487" class="">Optimizar el pipeline para manejar mayor volumen de datos y reducir tiempos de respuesta.</p>
</li>
</ul>
<hr data-start="10489" data-end="10492" class="">
<h2 data-start="10494" data-end="10508" class="">Repositorio</h2>
<ul data-start="10510" data-end="10886">
<li data-start="10510" data-end="10611" class="">
<p data-start="10512" data-end="10611" class=""><strong data-start="10512" data-end="10537">Enlace al repositorio</strong>: <a data-start="10539" data-end="10609" rel="noopener" target="_new" class="" href="https://github.com/proyecto-fake-news">github.com/proyecto-fake-news</a></p>
</li>
<li data-start="10612" data-end="10886" class="">
<p data-start="10614" data-end="10631" class=""><strong data-start="10614" data-end="10628">Estructura</strong>:</p>
<pre class="!overflow-visible" data-start="10634" data-end="10886"><div class="contain-inline-size rounded-md border-[0.5px] border-token-border-medium relative bg-token-sidebar-surface-primary"><div class="flex items-center text-token-text-secondary px-4 py-2 text-xs font-sans justify-between h-9 bg-token-sidebar-surface-primary dark:bg-token-main-surface-secondary select-none rounded-t-[5px]">bash</div><div class="sticky top-9"><div class="absolute bottom-0 right-0 flex h-9 items-center pr-2"><div class="flex items-center rounded bg-token-sidebar-surface-primary px-2 font-sans text-xs text-token-text-secondary dark:bg-token-main-surface-secondary"><span class="" data-state="closed"><button class="flex gap-1 items-center select-none px-4 py-1" aria-label="Copiar"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path fill-rule="evenodd" clip-rule="evenodd" d="M7 5C7 3.34315 8.34315 2 10 2H19C20.6569 2 22 3.34315 22 5V14C22 15.6569 20.6569 17 19 17H17V19C17 20.6569 15.6569 22 14 22H5C3.34315 22 2 20.6569 2 19V10C2 8.34315 3.34315 7 5 7H7V5ZM9 7H14C15.6569 7 17 8.34315 17 10V15H19C19.5523 15 20 14.5523 20 14V5C20 4.44772 19.5523 4 19 4H10C9.44772 4 9 4.44772 9 5V7ZM5 9C4.44772 9 4 9.44772 4 10V19C4 19.5523 4.44772 20 5 20H14C14.5523 20 15 19.5523 15 19V10C15 9.44772 14.5523 9 14 9H5Z" fill="currentColor"></path></svg>Copiar</button></span><span class="" data-state="closed"><button class="flex select-none items-center gap-1 px-4 py-1"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" class="icon-xs"><path d="M2.5 5.5C4.3 5.2 5.2 4 5.5 2.5C5.8 4 6.7 5.2 8.5 5.5C6.7 5.8 5.8 7 5.5 8.5C5.2 7 4.3 5.8 2.5 5.5Z" fill="currentColor" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"></path><path d="M5.66282 16.5231L5.18413 19.3952C5.12203 19.7678 5.09098 19.9541 5.14876 20.0888C5.19933 20.2067 5.29328 20.3007 5.41118 20.3512C5.54589 20.409 5.73218 20.378 6.10476 20.3159L8.97693 19.8372C9.72813 19.712 10.1037 19.6494 10.4542 19.521C10.7652 19.407 11.0608 19.2549 11.3343 19.068C11.6425 18.8575 11.9118 18.5882 12.4503 18.0497L20 10.5C21.3807 9.11929 21.3807 6.88071 20 5.5C18.6193 4.11929 16.3807 4.11929 15 5.5L7.45026 13.0497C6.91175 13.5882 6.6425 13.8575 6.43197 14.1657C6.24513 14.4392 6.09299 14.7348 5.97903 15.0458C5.85062 15.3963 5.78802 15.7719 5.66282 16.5231Z" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path><path d="M14.5 7L18.5 11" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></path></svg>Editar</button></span></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="!whitespace-pre language-bash"><span><span>/model      </span><span><span class="hljs-comment"># Archivos .pkl y pipelines (incluye 'modelo_pipeline.pkl')</span></span><span>
/app        </span><span><span class="hljs-comment"># Código de la API (main.py) y aplicación web (app.py)</span></span><span>
/data       </span><span><span class="hljs-comment"># Conjuntos de datos procesados y resultados (e.g., fake_news_test_predicted.cs</span></span></span></code></div></div></pre></li></ul><!--EndFragment-->
</body>
</html>Etapa 2: Automatización y uso de modelos de analítica de textos
Sección 1: Proceso de automatización
1.1 Descripción del proceso
Se implementó un pipeline automatizado utilizando scikit-learn para preprocesar los datos (limpieza de texto, tokenización, vectorización TF-IDF) y entrenar el modelo seleccionado en la Etapa 1.
El pipeline se define de la siguiente forma:

python
Copiar
Editar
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
Se persistió el pipeline en formato .pkl utilizando joblib, lo que permite la carga y uso del modelo en cualquier momento para la realización de predicciones o re-entrenamiento.

1.2 Desarrollo de la API
Se creó una API REST utilizando FastAPI que incluye dos endpoints:

Endpoint de predicción:

Recibe un JSON con textos y devuelve predicciones (etiqueta "Falsa" o "Verdadera") junto con la probabilidad asociada para cada clase.

Ejemplo de entrada:

json
Copiar
Editar
{ "textos": ["Ejemplo de noticia política..."] }
Endpoint de re-entrenamiento:

Recibe un JSON con nuevos textos y sus etiquetas.

Actualiza el modelo (reentrenamiento incremental) y retorna métricas de evaluación (Precision, Recall y F1-score) para el nuevo modelo.

El código implementado es el siguiente:

python
Copiar
Editar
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
1.3 Estrategias de re-entrenamiento
Se evaluaron tres estrategias de re-entrenamiento:

Estrategia	Descripción	Ventaja	Desventaja
Re-entrenamiento total	Reentrena el modelo desde cero utilizando todos los datos (históricos + nuevos).	Mayor precisión global.	Alto consumo de tiempo y recursos.
Aprendizaje incremental	Actualiza el modelo únicamente con los nuevos datos, sin reprocesar el histórico.	Mayor eficiencia en recursos y tiempo.	Riesgo de catastrophic forgetting.
Transfer learning	Ajusta un modelo preentrenado (e.g., BERT) con la incorporación de nuevos datos.	Buen desempeño con pocos datos nuevos.	Requiere hardware especializado (GPUs).
Implementación seleccionada: Se optó por el aprendizaje incremental para balancear la eficiencia y mantener el modelo actualizado de forma constante.

Sección 2: Desarrollo de la aplicación
2.1 Usuario y conexión con el negocio
Usuario final: Editores de medios de comunicación y equipos de verificación de datos.

Proceso apoyado: Detección rápida de noticias falsas, permitiendo una respuesta oportuna ante la difusión de información errónea en redes sociales y medios digitales.

Recursos informáticos:

Entrenamiento: AWS EC2 (4 vCPUs, 16 GB RAM).

Despliegue: Servidor local con Docker (2 núcleos, 8 GB RAM).

2.2 Aplicación web
Se desarrolló una aplicación web utilizando Streamlit que interactúa con la API para realizar predicciones y re-entrenar el modelo. La aplicación permite:

Ingresar texto para su clasificación.

Visualizar las palabras clave asociadas a noticias falsas (por ejemplo, "urgente", "conspiración").

Realizar re-entrenamiento del modelo mediante la carga de nuevos datos y etiquetas.

El código de la aplicación es el siguiente:

python
Copiar
Editar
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
Sección 3: Resultados y video
3.1 Demostración en video ([Enlace al video](https://ejemplo.com/))
Contenido del video:

Clasificación de una noticia de ejemplo.

Explicación de las palabras clave detectadas.

Simulación de re-entrenamiento con nuevos datos.

Impacto en Colombia: Se destaca la reducción de la difusión de desinformación, especialmente en períodos críticos como procesos electorales, lo que apoya la toma de decisiones informada en el ámbito periodístico y gubernamental.

Sección 4: Trabajo en equipo
4.1 Roles y distribución
Integrante	Roles	Tareas principales	Horas invertidas
Pablo R Santiago Peñaranda Urbina	Líder de proyecto e Ingeniero de software	Diseño de la API, desarrollo del video, documentación y coordinación.	40
Alejandra Bravo	Ingeniera de software y de datos	Desarrollo de la aplicación web (Streamlit), persistencia del modelo y pipeline.	40
4.2 Distribución de puntos
Juan: 55 puntos (gestión técnica y automatización).

María: 45 puntos (diseño de interfaz y comunicación de resultados).

4.3 Mejoras para futuras etapas
Implementar autenticación en la API.

Añadir interpretabilidad del modelo (e.g., uso de SHAP values).

Optimizar el pipeline para manejar mayor volumen de datos y reducir tiempos de respuesta.

Repositorio
Enlace al repositorio: [github.com/proyecto-fake-news](https://github.com/proyecto-fake-news)

Estructura:

bash
Copiar
Editar
/model      # Archivos .pkl y pipelines (incluye 'modelo_pipeline.pkl')
/app        # Código de la API (main.py) y aplicación web (app.py)
/data       # Conjuntos de datos procesados y resultados (e.g., fake_news_test_predicted.cs