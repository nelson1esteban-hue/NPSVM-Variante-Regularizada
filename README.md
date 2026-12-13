# Variante regularizada del modelo Nonparallel Support Vector Machine (NPSVM)

**Nelson Esteban González Uribe**  
Ingeniería Civil Industrial — Universidad Diego Portales, 2026.

Repositorio académico de programas, datos, resultados experimentales y recursos gráficos de la investigación.

## Versión de referencia para la entrega

La rama **[solar-yeast4-lineal](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/tree/solar-yeast4-lineal)** contiene el consolidado actualizado de los experimentos, incluidas las selecciones lineales definitivas de Solar y Yeast4. Esta rama es la referencia para consultar los resultados de la investigación. La rama predeterminada conserva el estado anterior de los experimentos.

| Configuración (rama de referencia) | NPSVM original | NPSVM regularizado |
|---|---:|---:|
| BACCU medio de 16 bases — lineal | 79,58 % | 80,57 % |
| BACCU medio de 16 bases — RBF | 80,67 % | 82,97 % |
| PneumoniaMNIST — lineal (prueba) | 82,01 % | 82,01 % |
| PneumoniaMNIST — RBF (prueba) | 77,78 % | 77,78 % |

## Recursos de la rama de referencia

- [Programas lineales](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/tree/solar-yeast4-lineal/codigo/lineal)
- [Programas RBF](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/tree/solar-yeast4-lineal/codigo/rbf)
- [Programas de PneumoniaMNIST](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/tree/solar-yeast4-lineal/codigo/pneumoniamnist)
- [Datos y particiones](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/tree/solar-yeast4-lineal/datos)
- [Consolidado de resultados](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/blob/solar-yeast4-lineal/resultados/consolidados/Capitulo_5_Resultados.csv)
- [Figuras, imágenes y scripts disponibles](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/tree/solar-yeast4-lineal/figuras)
- [Descripción del protocolo, instrucciones de ejecución y alcance de reproducción](https://github.com/nelson1esteban-hue/NPSVM-Variante-Regularizada/blob/solar-yeast4-lineal/README.md)

La variante añade una penalización cuadrática del sesgo (b²/2) a cada problema primal del NPSVM. La evaluación convencional utiliza CV10 con selección y reporte sobre los mismos pliegues. Los contrastes exploratorios no establecen superioridad general, y la aplicación médica no constituye validación clínica. Los materiales de terceros están sujetos a sus condiciones de uso y permisos de redistribución.
