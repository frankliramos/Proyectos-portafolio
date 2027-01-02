# Cómo contribuir a Proyectos-portafolio

[English version](./CONTRIBUTING.md)

## Incidencias y solicitudes de cambios

Abre una [incidencia en GitHub](https://github.com/frankliramos/Proyectos-portafolio/issues) para informar de errores, enlaces rotos o problemas de documentación. Indica el proyecto, los archivos, el resultado esperado y, si puedes, los pasos para reproducir el problema. Para proponer mejoras, usa la etiqueta `enhancement` y explica qué cambiarías y por qué. Enlaza los datos, artículos o herramientas pertinentes.

Crea una copia del repositorio en tu cuenta y abre una rama para el cambio.

```bash
git checkout -b feature/your-description
```

Registra el cambio, sube la rama a tu copia y abre una solicitud de cambios con una explicación del propósito.

```bash
git commit -m "Fix: correct typo in sales forecasting README"
git push origin feature/your-description
```

## Código y documentación

- Sigue PEP 8 y limita las líneas de Python a 100 caracteres. Usa anotaciones de tipos cuando sea práctico y docstrings breves de estilo Google para las funciones y clases públicas.
- Ordena las celdas de los notebooks según su ejecución y explica los pasos principales en Markdown. Antes de registrar cambios, borra las salidas con `Kernel → Restart & Clear Output`. Puedes usar nombres como `01_eda_projectname.ipynb` y `02_modeling.ipynb`.
- Actualiza `README.md` y `README_ES.md` cuando el cambio afecte a ambas versiones. Documenta los módulos nuevos y excluye credenciales, claves privadas y datos personales de la solicitud.

Usa estos comandos para formatear y revisar el código Python.

```bash
black .
flake8 . --max-line-length=100
```

Para mantenimiento predictivo de turbofanes (Proyecto 1), ejecuta `python -m pytest` desde la carpeta del proyecto.

Para comprobar los tres paneles SQL, ejecuta `python -m pytest tests` desde la raíz del repositorio.

El README principal describe la estructura del repositorio. En los proyectos con directorios de datos, `data/raw/` contiene los originales y `data/processed/` los derivados.

## Licencia y contacto

Las contribuciones se rigen por la [licencia MIT](LICENSE) del repositorio.

Franklin Ramos · [GitHub](https://github.com/frankliramos) · [Proyectos-portafolio](https://github.com/frankliramos/Proyectos-portafolio)
