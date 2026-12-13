# Guion de la presentación · EFT SCY1102

Para la PPT [`evidencia/Presentacion_EFT_SCY1102.pptx`](../evidencia/Presentacion_EFT_SCY1102.pptx) (13 diapositivas).
Duración prevista: **9:40**, con 20 segundos de margen sobre los 10 minutos.

Las preguntas cruzadas están en la [guía de defensa, §4](guia_defensa_eft.md).

## Turnos

| # | Inicio | Seg. | Expositor | Diapositiva |
|---|---|---|---|---|
| 1 | 0:00 | 25 | Rafa | Portada |
| 2 | 0:25 | 45 | Rafa | Contexto, problema y decisión |
| 3 | 1:10 | 45 | Miguel | Stakeholders y requerimientos |
| 4 | 1:55 | 45 | Francis | Alcance y metodología |
| 5 | 2:40 | 50 | Maicol | Evaluación financiera |
| 6 | 3:30 | 50 | Rafa | Riesgos |
| 7 | 4:20 | 40 | Miguel | Monitoreo y control |
| 8 | 5:00 | 45 | Francis | Ingeniería de datos |
| 9 | 5:45 | 45 | Maicol | Optimización y overfitting |
| 10 | 6:30 | 45 | Rafa | Resultados en prueba |
| 11 | 7:15 | 50 | Miguel | Explicabilidad y MVP |
| 12 | 8:05 | 45 | Francis | Sesgos y ética |
| 13 | 8:50 | 50 | Maicol | Conclusiones y Fase 2 |

Hablen a ritmo tranquilo. Las cifras exactas están en pantalla: cuando el texto diga "casi cien mil", no lean el número completo.

---

## 1 · Portada · Rafa · 0:00

> Buenos días. Somos Rafa, Miguel, Francis y Maicol, y presentamos el Caso 5: predecir qué pacientes diabéticos volverán al hospital antes de 30 días. Construimos un modelo y una aplicación para decidir a quién llamar primero.

## 2 · Contexto, problema y decisión · Rafa · 0:25

> Partimos de más de cien mil encuentros de 130 hospitales de Estados Unidos. Sacamos las altas por fallecimiento u hospicio, porque esos pacientes no pueden readmitirse. De los que quedan, 1 de cada 9 vuelve antes de 30 días, y cada reingreso ocupa en promedio 4,4 días de cama. Muchos se pueden evitar con un llamado a tiempo, pero no se puede llamar a todos. La decisión que mejoramos es a quién llamar primero. Y ojo: un modelo que nunca alerta acertaría casi el 89 % de las veces y no serviría de nada.

**Entrega:** "Miguel les muestra para quién trabajamos."

## 3 · Stakeholders y requerimientos · Miguel · 1:10

> Identificamos cinco actores: la jefatura clínica, que decide a quién priorizar; el equipo post-alta, que hace las llamadas; los pacientes; la dirección y finanzas, que paga los días-cama; y el equipo de datos, que mantiene el modelo. Priorizamos los requerimientos con MoSCoW. Son obligatorios la predicción individual, la limpieza de datos, el recall mínimo y la anonimización con auditoría de sesgos. Son deseables la agrupación de diagnósticos con manejo del desbalance y un proceso de datos de menos de 5 minutos, que medimos en 26 segundos. Las metas: recall de al menos 75 % y cero identificadores expuestos.

**Entrega:** "Francis explica hasta dónde llega el proyecto."

## 4 · Alcance y metodología · Francis · 1:55

> El producto incluye el modelo XGBoost, una aplicación en Streamlit, la predicción por lotes desde un archivo CSV y la auditoría de equidad. Queda fuera la integración con la ficha electrónica, la operación en producción y la validación con datos chilenos. Trabajamos con datos públicos desidentificados, 115 horas-hombre y cero gasto en infraestructura. Usamos CRISP-DM para los datos y el modelo, y PMBOK para costo, plazo y riesgos. Descartamos Scrum porque no teníamos un cliente revisando cada sprint, y MLOps porque no hay un sistema en producción que operar.

**Entrega:** "Maicol muestra cuánto cuesta."

## 5 · Evaluación financiera · Maicol · 2:40

> Planificamos 115 horas a 25.000 pesos, más 15 % de contingencia: 3,31 millones. Gastamos 3,25 millones y nada en licencias ni infraestructura. Comparamos tres alternativas a un año. La nuestra, local, cuesta 3,31 millones. Una solución en la nube cuesta al menos 5,47 millones más licencias. El triaje manual no cuesta nada, pero no prioriza. Suponiendo un día-cama de 300.000 pesos y llamadas de 10.000, el modelo se paga si el seguimiento evita al menos el 5,2 % de las readmisiones que detecta. Eso es 1 de cada 19, y es lo que debe medir un piloto.

**Entrega:** "Rafa revisa los riesgos."

## 6 · Riesgos · Rafa · 3:30

> Evaluamos cada riesgo con probabilidad por impacto, de 1 a 5. En lo técnico, el desbalance de clases se mitigó ponderando los casos positivos y ajustando el umbral; los datos faltantes, descartando columnas e imputando el resto. En lo legal, está la privacidad bajo las leyes 19.628 y 21.719, y HIPAA en el origen: los datos vienen desidentificados y la predicción por lotes no muestra identificadores. En lo financiero, la desviación de horas está cerrada, y las falsas alarmas se controlan subiendo el umbral según la capacidad de llamadas. En lo ético, queda abierto un sesgo por edad, que veremos al final.

**Entrega:** "Miguel muestra cómo controlamos la ejecución."

## 7 · Monitoreo y control · Miguel · 4:20

> En la semana 12 hubo una sola desviación: la limpieza. Planificamos 40 horas y usamos 55. La causa fueron los datos faltantes, los pacientes repetidos y los códigos especiales. Francis apoyó a Maicol, y las 15 horas extra se cubrieron con la contingencia de 17. Cerramos en 130 horas y 3,25 millones, dentro del presupuesto. La lección: reservar la contingencia para preparar los datos.

**Entrega:** "Francis explica esa preparación."

## 8 · Ingeniería de datos · Francis · 5:00

> Cuatro decisiones hacen que el resultado sea honesto. Primero, excluimos a fallecidos y hospicio. Segundo, hay pacientes con varias hospitalizaciones, así que dividimos los datos por paciente: 60 % para entrenar, 20 % para validar y 20 % para probar. Una prueba automática verifica que ningún paciente esté en dos conjuntos. Tercero, la imputación y las transformaciones se ajustan solo con los datos de entrenamiento. Cuarto, los más de 700 códigos de diagnóstico se agrupan en 9 categorías clínicas más una de desconocido.

**Entrega:** "Maicol compara los modelos."

## 9 · Optimización y overfitting · Maicol · 5:45

> Comparamos una línea base, una regresión logística y XGBoost, con la misma preparación de datos. XGBoost gana en las tres métricas, con un ROC-AUC de 0,676. La ventaja sobre la regresión logística es pequeña y lo decimos tal cual; lo elegimos además porque permite explicar cada predicción. El umbral de 0,414 se eligió en validación, maximizando F2, que da más peso al recall. Contra el sobreajuste limitamos la profundidad de los árboles y regularizamos: entre entrenamiento y prueba el ROC-AUC baja solo 3,3 puntos.

**Entrega:** "Rafa presenta los resultados."

## 10 · Resultados en prueba · Rafa · 6:30

> Con datos que el modelo no había visto, detecta 1.696 de 2.188 readmisiones: un recall de 77,5 %, sobre la meta de 75 %. El costo es la precisión, 14,7 %: solo 1 de cada 7 alertas termina en readmisión. Hay casi 9.900 falsas alarmas y 492 casos que no detectamos. Lo aceptamos porque los costos son desiguales: una llamada preventiva cuesta del orden de 10.000 pesos, y un reingreso ocupa más de cuatro días de cama. El modelo prioriza llamadas; no diagnostica.

**Entrega:** "Miguel muestra por qué alerta."

## 11 · Explicabilidad y MVP · Miguel · 7:15

> El modelo no es una caja negra. Con los valores SHAP vemos cuánto pesa cada variable. Las hospitalizaciones previas y el destino al alta suman el 47 % del impacto, algo coherente con la práctica clínica. La aplicación tiene cuatro vistas: Inicio, con los indicadores clave; Evaluación individual, que muestra la probabilidad, el nivel de riesgo y las variables que influyeron; Predicción por lotes, que entrega una lista priorizada y anonimizada; y Métricas y auditoría. El riesgo se muestra con color, símbolo y texto, para no depender solo del color.

**Entrega:** "Francis revisa si funciona igual para todos."

> **Si hay demo en vivo:** las cuatro vistas de la diapositiva están en la rama `main`. La app de `fase2-firebase` se organiza por roles (Jefe Clínico y Trabajador Post-Alta) y no coincide con este texto. Decidan antes cuál abrir.

## 12 · Sesgos y ética · Francis · 8:05

> Medimos el recall por grupo. Por raza el modelo es parejo, con solo 2 puntos de diferencia entre los grupos con muestra suficiente. Por edad la diferencia llega a 26 puntos: entre 20 y 29 años detecta el 89 %, pero entre 30 y 59 años queda bajo la meta, entre 63 y 72 %. Hay además un sesgo de supervivencia: no vemos reingresos en hospitales fuera de la red. Es un riesgo abierto, y proponemos monitorearlo y recalibrar por edad en el piloto.

**Entrega:** "Maicol cierra."

## 13 · Conclusiones y Fase 2 · Maicol · 8:50

> Cumplimos el plan: detectamos el 77,5 % de las readmisiones tempranas, cerramos dentro del presupuesto y la predicción por lotes no expone identificadores. Aprendimos a reservar contingencia para los datos y a comunicar con honestidad la precisión baja y el sesgo por edad. En la Fase 2 ya construimos una plataforma con roles de Jefe Clínico y Post-Alta, persistencia en Firebase e informes PDF. Quedan pendientes los umbrales por edad y el historial de cada paciente. Recomendamos un piloto de 3 meses con datos locales. Gracias; quedamos atentos a sus preguntas.

---

## Antes de ensayar

- **Diapositiva 13:** la PPT lista "Umbral por edad" y "Variables longitudinales" dentro de la Fase 2. No están implementados, por eso el guion los presenta como pendientes.
- **Privacidad en la Fase 2:** la plataforma muestra nombre y RUT al equipo clínico. "Cero identificadores" se refiere a la predicción por lotes. Si preguntan: *"La predicción por lotes excluye `patient_nbr` y `encounter_id`. La plataforma de seguimiento sí muestra nombre y RUT, porque el equipo necesita saber a quién llamar; los datos incluidos para la demostración son ficticios, y antes de usar datos reales habría que cumplir la normativa de protección de datos."*
- **Supuestos:** el costo de la llamada y del día-cama no salen de los datos. Preséntenlos siempre como supuestos.
- **Cronometren un ensayo completo.** Si se pasan de 10 minutos, recorten primero la lista de vistas (diapositiva 11) y la de actores (diapositiva 3).
