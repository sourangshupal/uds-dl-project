# Local development

Run `uv sync --extra dev` and `uv run pytest -q`. The first sync creates `uv.lock`; Docker builds require that lock file. Commit the resulting lock file if the project is placed under version control. Use `uv run summarizer-ingest`, `uv run summarizer-prepare`, then `uv run summarizer-train`. Raw dataset download can be large. Edit the YAML configs before a longer run. Lower batch size, input length or training subset if memory is insufficient. CUDA is selected automatically when available; Apple Silicon and CPU-only hosts run training on CPU or the backend selected by Transformers. Local Docker on macOS does not expose an NVIDIA GPU.

For the local Streamlit application, run `uv sync --locked --extra dev --extra ui`,
then start `uv run --locked --extra ui summarizer-serve` and, in a second terminal,
`uv run --locked --extra ui streamlit run streamlit_app.py --server.address 127.0.0.1`.
Visit `http://localhost:8501`. Set `SUMMARIZER_API_URL` to change the API base URL.
The API must already have a local model artifact, and the interface is not an
authenticated public deployment. Test everything with
`uv run --locked --extra dev --extra ui pytest -q`.

The inference service uses `artifacts/models/latest` by default. To serve a different artifact, set `MODEL_PATH` to its directory. Articles beyond the model input window are split into chunks; their summaries are concatenated and may be repetitive or contain unsupported facts. Training currently truncates articles to its configured input length.

Build and run the inference container after creating a local model artifact:

```sh
docker build -f docker/Dockerfile.inference -t uds-summarizer-inference .
docker run --rm -p 8000:8000 -v "$(pwd)/artifacts/models/latest:/model:ro" -e MODEL_PATH=/model uds-summarizer-inference
curl http://localhost:8000/health
curl -X POST http://localhost:8000/summarize -H 'Content-Type: application/json' -d '{"text":"A short article about a local event."}'
```

Training image on an NVIDIA Linux host with the NVIDIA container toolkit:

```sh
docker build -f docker/Dockerfile.train -t uds-summarizer-train .
docker run --rm --gpus all -v "$(pwd)/data:/app/data" -v "$(pwd)/artifacts:/app/artifacts" uds-summarizer-train
```

The first run needs access to Hugging Face to download the model. Container images do not include local models or data.
