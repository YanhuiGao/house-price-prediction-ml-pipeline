# Run the dashboard

Use the project root and Python 3.12. Activate a clean virtual environment. Install [runtime dependencies](../requirements.txt) for the app or [development dependencies](../requirements-dev.txt) to include the analysis tools.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

Open localhost on port 8501. The [four-screen walkthrough](streamlit_walkthrough.md) includes three check values. All predictions use the supplied model. Never load an untrusted Joblib file. The loader verifies the packaged file digest before deserialization.

## Docker

```bash
docker build -t house:listing .
docker run --rm -p 127.0.0.1:8501:8501 house:listing
```

The [Dockerfile](../Dockerfile) uses Python 3.12.16 and runs as UID 10001. The [build filter](../.dockerignore) includes the dashboard, four pages, configuration, six CSV tables, runtime requirements and one fitted pipeline. Development transactions are included in the dashboard data. Check usage rights before distributing the image.

The build checks dependency compatibility, 22 input fields, 34 transformed columns and one prediction explanation. The health endpoint is /_stcore/health. For an offline build, supply PIP_NO_INDEX=1 and PIP_FIND_LINKS pointing at a wheel mirror accessible during the build, with the base image already present.

## Regression checks

After the Python preparation step, run these in the development environment.

```bash
python tests/check.py outputs/python/feature_rows.csv
python tests/page_check.py
python tests/refinement_check.py
```

If startup fails, check the project root, model digest and pinned packages. Restore missing data from the package. Reproducing the analysis does not update the dashboard tables or model automatically.
