# Google Colab & Colab MCP Guide

This guide covers two ways to use Google Colab with the project:

1. **Interactive Notebook:** Upload `notebooks/colab_summarizer_training.ipynb` to Google Colab and run the full pipeline (data → baseline check → fine-tune → evaluate → Hugging Face Hub → fresh download).
2. **Colab MCP Server:** Let a local AI agent (such as Kimi Code) provision Colab GPU runtimes, execute the notebook cells headlessly, and verify everything on an L4, T4, or A100 GPU.

### Notebook & MCP Workflow

```mermaid
flowchart TD
    subgraph Notebook["24-Cell Colab Notebook Flow"]
        N1["Cells 1–5: Install deps, load secrets,<br/>detect GPU (BF16 on L4/A100, FP16 on T4)"]
        N2["Cells 6–8: Download CNN/DailyMail<br/>& select 2,000 / 100 / 100 splits"]
        N3["Cells 9–12: Baseline quality check<br/>(ROUGE + repetition flags BEFORE training)"]
        N4["Cells 13–16: Random-window tokenization<br/>& BF16/FP16 fine-tuning with W&B"]
        N5["Cells 17–18: Post-training evaluation<br/>& Baseline vs. Fine-Tuned table"]
        N6["Cells 19–23: Push weights + model card to<br/>HF Hub → fresh download → predict"]
        N1 --> N2 --> N3 --> N4 --> N5 --> N6
    end

    subgraph MCP["Headless Agent Execution (Colab MCP)"]
        M1["Kimi Code session"] --> M2["Local stdio proxy<br/>(refreshes Keyring OAuth token)"]
        M2 --> M3["https://colaboratory.googleapis.com/mcp"]
        M3 --> M4["create_runtime (L4 GPU)<br/>create_session → execute_code per cell"]
        M4 --> M5["delete_runtime (stops compute charges)"]
    end
```

---

## Part 1: Running the Standalone Notebook in Colab

`notebooks/colab_summarizer_training.ipynb` is completely self-contained (24 cells: 9 Markdown + 15 Code). It does not require cloning the repository.

### 1.1 Upload & GPU selection

1. Download `notebooks/colab_summarizer_training.ipynb` from the `deployment/aws` branch.
2. Go to [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook**.
3. Choose your GPU under **Runtime → Change runtime type**:

| Colab GPU | VRAM | Precision (auto-detected) | Per-device batch | Grad. accumulation | Effective batch |
|---|---:|---|---:|---:|---:|
| **NVIDIA T4** | 16 GB | **FP16** (`fp16=True`) | `2` *(try `4`)* | `4` *(or `2`)* | **8** |
| **NVIDIA L4** | 24 GB | **BF16 + TF32** (`bf16=True`) | `4` | `2` | **8** |
| **NVIDIA A100** | 40/80 GB | **BF16 + TF32** | `8` *(try `16`)* | `1` | **8** |

> **Why BF16 on L4/A100?** FLAN-T5 can overflow FP16's narrow exponent range, causing `loss: 0.0` and `grad_norm: nan`. Cell 5 auto-detects Ampere+ GPUs (compute capability ≥ 8.0) and enables BF16.

### 1.2 Configure secrets & repository

In Colab's **🔑 Secrets** panel (left sidebar), add and enable notebook access for:
- `HF_TOKEN`: Hugging Face token with **write** permission (used for dataset download and pushing the model).
- `WANDB_API_KEY` *(optional)*: Weights & Biases API key. If omitted, training continues without W&B.

In **Cell 4**, set your Hugging Face destination:

```python
"hf_model_repo": "<your-hf-username>/flan-t5-cnn-dailymail",
```

### 1.3 Notebook flow (24 cells)

| Cells | Stage | What happens |
|---|---|---|
| 1–5 | Setup | Dependency install, pinned config, secure secrets, GPU & BF16/FP16 detection |
| 6–8 | Data ingestion | Download `abisee/cnn_dailymail` (`3.0.0`), validate, shuffle (seed 42), select 2,000/100/100 |
| 9–12 | **Baseline quality check** | Evaluate untrained FLAN-T5 on 100 test articles (ROUGE + repetition/number flags + 4 curated cases) |
| 13–16 | Fine-tuning | Random 512-token window tokenization, single W&B run, BF16/FP16 training with NaN guard |
| 17–18 | Post-training check | Same 100-article evaluation + side-by-side Baseline vs. Fine-Tuned comparison table |
| 19–20 | Hugging Face Hub push | Auto-generated model card + weights/tokenizer upload |
| 21–23 | Fresh download & predict | Reload from Hub into a fresh cache, run test + custom predictions, save JSON reports |
| 24 | Reference | Troubleshooting and 50k/100k scaling guide |

> **Note on Colab secrets warning:** When running outside the Colab web UI (e.g., headless MCP), `huggingface_hub` may print a warning that vault secrets require the Colab UI. Passing `token=HF_TOKEN` explicitly (as the notebook does) authenticates normally.

---

## Part 2: Setting Up the Hosted Colab MCP Server

Google's hosted Colab MCP endpoint (`https://colaboratory.googleapis.com/mcp`) exposes 10 tools to provision runtimes (`create_runtime`, `list_runtime_specs`), manage Jupyter sessions (`create_session`, `delete_session`), execute Python (`execute_code`), and clean up (`delete_runtime`).

### 2.1 Authenticate with the Colab CLI

```sh
# Install uv tool (or pip install google-colab-cli)
uv tool install google-colab-cli

# Log in with OAuth so the token includes the required 'colaboratory' scope
colab --auth oauth2 sessions
```

The token is stored securely in the macOS Keyring (`google-colab-cli`). Note that a plain `gcloud auth application-default login` does **not** include the `colaboratory` scope and will be rejected.

### 2.2 Enable the Colab API in a quota project

Google requires a Google Cloud project as the quota project (`x-goog-user-project` header):

```sh
gcloud auth login   # sign in with the same Google account used for Colab
gcloud projects list
gcloud services enable colaboratory.googleapis.com --project <your-project-id>
```

### 2.3 Configure Kimi Code (`~/.kimi-code/mcp.json`)

Because Google OAuth access tokens expire after 1 hour, the repository setup uses a tiny stdio-to-HTTP proxy (`~/.kimi-code/bin/colab-mcp-proxy.py`) that refreshes the Keyring token in memory on every call:

```json
{
  "mcpServers": {
    "colab": {
      "command": "/Users/<you>/.local/share/uv/tools/google-colab-cli/bin/python",
      "args": ["/Users/<you>/.kimi-code/bin/colab-mcp-proxy.py"],
      "toolTimeoutMs": 650000
    }
  }
}
```

Start a new Kimi Code session and run `/mcp` to confirm `colab` is connected.

### 2.4 Headless execution notes

- **Check before creating:** Call `get_subscription`, `list_runtime_specs`, and `list_runtimes` first to reuse an existing runtime.
- **Clean up:** Always call `delete_runtime` after testing so idle GPU VMs stop consuming Colab compute units.
- **300-second stream drop:** Long cells (such as the 100-article evaluation, ~6 minutes on L4) drop the HTTP response stream around 300s. The Jupyter kernel **continues running in the background**; poll with a lightweight `execute_code` call until the session is free.
- **Secrets injection:** Outside the Colab web UI, inject `HF_TOKEN` and `WANDB_API_KEY` into `os.environ` before Cell 4 rather than relying on the Colab Secrets vault.

### Verified Colab L4 Run (2026-12-12)

The full 24-cell notebook was executed on an L4 GPU (BF16 + TF32): 2,000 samples trained in **143s (13.99 samples/sec)**, validation loss **1.9674**, and the model + model card were published to [paulvision/flan-t5-cnn-dailymail](https://huggingface.co/paulvision/flan-t5-cnn-dailymail) and verified via a fresh Hub download.
