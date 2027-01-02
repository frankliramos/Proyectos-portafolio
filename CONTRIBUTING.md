# Contributing to Proyectos-portafolio

[Versión en español](./CONTRIBUTING_ES.md)

## Issues and pull requests

Open a [GitHub issue](https://github.com/frankliramos/Proyectos-portafolio/issues) for bugs, broken links or errors in the documentation. Include the project and file names, what you expected and, when possible, steps to reproduce the problem. For improvements, use the `enhancement` label and explain what would change and why. Link any relevant datasets, papers or tools.

Fork the repository and create a branch for your change.

```bash
git checkout -b feature/your-description
```

Commit the change, push the branch to your fork and open a pull request explaining what changed and why.

```bash
git commit -m "Fix: correct typo in sales forecasting README"
git push origin feature/your-description
```

## Code and documentation

- Follow PEP 8 and keep Python lines at or below 120 characters. Use type hints where practical and short Google-style docstrings for public functions and classes.
- Keep notebook cells in execution order and use Markdown to explain the main steps. Clear outputs before committing with `Kernel → Restart & Clear Output`. Example notebook names are `01_eda_projectname.ipynb` and `02_modeling.ipynb`.
- Update `README.md` and `README_ES.md` when a change affects both versions. Document new source modules and keep credentials, private keys and personal data out of the pull request.

Format and lint Python with the following commands.

```bash
black .
flake8 . --max-line-length=120
```

For turbofan predictive maintenance (Proyecto 1), run `python -m pytest` from its project folder.

To check the three SQL project dashboards, run `python -m pytest tests` from the repository root.

The root README describes the repository layout. In projects with data directories, `data/raw/` holds original data and `data/processed/` holds derived data.

## License and contact

Contributions use the repository's [MIT license](LICENSE).

Franklin Ramos · [GitHub](https://github.com/frankliramos) · [Proyectos-portafolio](https://github.com/frankliramos/Proyectos-portafolio)
