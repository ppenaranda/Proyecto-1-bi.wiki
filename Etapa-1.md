# Esquema para la Entrega del Proyecto de Detección de Noticias Falsas

---

## **Portada**  
- Título del proyecto.  
- Nombres de los integrantes del grupo.  
- Curso, semestre y fecha de entrega.  

---

## **Sección 1: Documentación del Proceso de Aprendizaje Automático**  
### **CanvasML Completo**  
| **Tarea de Aprendizaje**         | **Decisiones**                                                                 |  
|----------------------------------|-------------------------------------------------------------------------------|  
| **Tipo de aprendizaje**          | Supervisado (clasificación binaria).                                          |  
| **Resultados convertidos en acciones** | Etiquetado visual, reducción de alcance, alertas a equipos de fact-checking. |  
| **Fuentes de datos**             | Bases de datos internas (noticias etiquetadas), periódicos en línea (Público, La Marea, El Común). |  
| **Ingeniería de características**| Tokenización, TF-IDF, eliminación de stopwords, conversión de números a texto. |  
| **Modelos utilizados**           | Regresión Logística, Naive Bayes, Random Forest.                              |  
| **Métricas de monitoreo**        | Precisión, Recall, F1-Score, tasa de falsos positivos.                        |  

---

## **Sección 2: Entendimiento y Preparación de Datos**  
### **Análisis Exploratorio (EDA)**  
- Distribución de clases (falsas vs. verdaderas).  
- Perfilamiento de datos: longitud de texto, palabras más frecuentes por clase.  
- Calidad de datos: manejo de valores nulos, duplicados.  

### **Preprocesamiento**  
- Código de limpieza:  
  ```python  
  def preprocessing(texto):  
      # Tokenización, stopwords, conversión de números, etc.  