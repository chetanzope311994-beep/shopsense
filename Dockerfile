FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home app && chown app /app
USER app
COPY --chown=app shopsense shopsense
# Build the simulated shop into the image, so it starts ready to use.
RUN python -m shopsense.run

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "shopsense.app:app", "--host", "0.0.0.0", "--port", "8000"]
