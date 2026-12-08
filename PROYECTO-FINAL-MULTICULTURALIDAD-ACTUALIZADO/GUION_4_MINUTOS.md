# Guion de exposición · Vitalidad de las lenguas indígenas de México

## 0:00–0:45 · Categoría y problema

“Elegí la categoría Multiculturalidad y la base Población de habla indígena del INALI, con datos de INEGI. México tiene 67 lenguas indígenas en el comparativo censal. Mi pregunta es qué estructura demográfica acompaña a las lenguas que perdieron hablantes entre 2015 y 2020, para saber dónde conviene revisar primero con las comunidades. Crucé ocho tablas por lengua: trayectoria 2010–2015–2020, edad, español, alfabetismo, escolaridad y dispersión por entidad.”

## 0:45–1:40 · Variables y resultado

“Calculé ocho variables por lengua, por ejemplo el porcentaje de hablantes de 3 a 14 años y de 60 años o más. Primero agrupé las lenguas en cuatro perfiles sin usar la variable de disminución. Después comprobé qué pasó: en el perfil joven y numeroso solo 1 de 14 lenguas perdió hablantes, y en los perfiles envejecidos más de la mitad. También entrené un Random Forest. Su accuracy fue de 59.8 %, parecido a la clase mayoritaria con 61.2 %, y lo comparé con una regresión logística. Con 67 lenguas el clasificador es solo un apoyo exploratorio, y los perfiles son el resultado más sólido.”

## 1:40–2:30 · Propuesta estratégica e impacto social

“Groq recibe la lengua, sus cifras, el perfil y la probabilidad. Le pido una prioridad inmediata, una acción de mediano plazo y un indicador de seguimiento, siempre construidos con las comunidades. Para la lengua maya, una propuesta de referencia sería un diagnóstico de transmisión intergeneracional en los hogares y las escuelas, medido con el porcentaje de niños que la hablan.”

Este ejemplo es una idea de referencia para el guion. En la demo, resume una recomendación que aparezca realmente en la respuesta de Groq.

## 2:30–4:00 · Demostración y cierre

1. En el panel lateral elige **Maya**. Muestra la caída de 859 607 a 774 755 hablantes (−9.9 %) y la gráfica por edad con pocos niños.
2. Señala el perfil **Envejecida** y la probabilidad de disminución que aparece en pantalla.
3. Compara con **Tseltal**: perfil joven y numeroso, y creció 5.8 %.
4. En **Propuestas con Groq** elige **Educación bilingüe e intercultural**, pulsa el botón y comenta una acción y el indicador.
5. Abre **Validación del modelo**, muestra la tabla contra la clase mayoritaria y la advertencia de limitaciones. Descarga el **reporte PDF** y cierra con: “El valor de este tablero es señalar qué lenguas merecen una revisión más cercana. Decidir qué hacer requiere datos locales y la voz de las comunidades hablantes.”

Para ensayar, configura la clave antes de la presentación y deja cargada la lengua Maya. Si la red falla, usa una captura de una respuesta real obtenida en el ensayo y muestra en vivo la clasificación.
