# Running the VLM Worker on a RunPod GPU — from input clip to output JSON

This guide runs the **whole VLM Worker by itself on one RunPod GPU pod**, with **no Backend and no RabbitMQ**.
You give it video clips (or images) plus a small JSON file of jobs, and it writes one result JSON per job.

```text
                         one RunPod pod (Linux + NVIDIA GPU)
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │                                                                               │
 │  samples/my_jobs.json ──►  VLM Worker  (python -m src.main, CPU)              │
 │  evidence/*.mp4|*.jpg ──►   L1 receiver (local_json) → L2 validate → L3 load  │
 │                             → L4 3 s chunks @ 8 FPS → L5 prompts              │
 │                             → L8 Pass 1 ─────HTTP──►  vLLM server (GPU)       │
 │                             → L9 BERTScore merge (CPU)   localhost:8000       │
 │                             → L10 Pass 2 ────HTTP──►  (Layer 7, same pod)     │
 │                             → L11 validate → L12 sender (local_file)          │
 │                                     │                                         │
 │  outputs/results/<event_id>.json ◄──┘     outputs/dlq.jsonl (broken jobs)     │
 └───────────────────────────────────────────────────────────────────────────────┘
```

Two programs run in the pod:

| Program | What it does | Runs on | Started with |
| :--- | :--- | :--- | :--- |
| **vLLM server** (Layer 7) | Loads the vision-language model once and answers HTTP requests | GPU | `bash scripts/start_vllm_server.sh .env` |
| **VLM Worker** (Layers 1–12) | Reads jobs, cuts clips into frames, asks vLLM, merges, writes results | CPU | `python -m src.main --env-file .env` |

> **Time and money:** the first setup takes about **30–45 minutes**, most of it downloads. Later runs on the
> same pod (or a restarted pod with the same volume) start in about 3–5 minutes. RunPod bills by the second
> while the pod is **running**, so always do Step 15 (stop the pod) when you finish.

---

## Contents

1. [Before you start](#step-0--before-you-start)
2. [Create the pod](#step-1--create-the-pod)
3. [Open a terminal and check the GPU](#step-2--open-a-terminal-and-check-the-gpu)
4. [Make downloads persistent](#step-3--make-downloads-persistent)
5. [Get the code onto the pod](#step-4--get-the-code-onto-the-pod)
6. [Install vLLM (GPU environment)](#step-5--install-vllm-gpu-environment)
7. [Create and edit `.env`](#step-6--create-and-edit-env)
8. [Start the vLLM server](#step-7--start-the-vllm-server-layer-7)
9. [Install the worker (CPU environment)](#step-8--install-the-worker-cpu-environment)
10. [Check everything before the real run](#step-9--check-everything-before-the-real-run)
11. [Prepare the input](#step-10--prepare-the-input)
12. [Run the worker](#step-11--run-the-worker)
13. [Read the output](#step-12--read-the-output)
14. [Download the results](#step-13--download-the-results)
15. [Run again / change settings](#step-14--run-again-or-change-settings)
16. [Stop the pod](#step-15--stop-the-pod-do-not-skip)
17. [Troubleshooting](#troubleshooting)
18. [Quick checklist](#quick-checklist)

---

## Step 0 — Before you start

You need:

- A **RunPod account** with some credit (Billing → add credit). A few dollars is enough for a first test.
- Access to this repository (`https://github.com/Vigilume/VLM-worker-`). If it is **private**, create a GitHub
  *Personal Access Token* (GitHub → Settings → Developer settings → Personal access tokens → *Fine-grained*,
  read access to this repo). You paste it as the password when `git clone` asks.
- A few **test clips** (`.mp4`, `.avi`, `.mkv`, `.mov`) or images (`.jpg`, `.jpeg`, `.png`). If you have none,
  the repo can generate synthetic ones (Step 10A).

Choose the model and GPU:

| Purpose | `VLLM_MODEL` | Weights (download) | GPU (VRAM) | Suggested RunPod GPUs |
| :--- | :--- | :--- | :--- | :--- |
| **Development / first run** (recommended) | `Qwen/Qwen3-VL-8B-Instruct` | ≈ 17 GB | **48 GB** comfortable, 24 GB works with smaller settings | A40, L40S, RTX A6000 (48 GB) · RTX 4090, L4, A5000 (24 GB) |
| Production model from the architecture docs | `Qwen/Qwen3.5-27B` | ≈ 55 GB | **80 GB** | A100 80 GB, H100 80 GB |

> Start with the **8B model on a 48 GB GPU**. It is the cheapest setup that runs the default settings
> (`VLLM_MAX_MODEL_LEN=32768`, up to 32 images per request) without memory tuning.

---

## Step 1 — Create the pod

RunPod's website changes from time to time; the names below may differ slightly.

1. Log in at runpod.io → **Pods** → **Deploy** (or **+ GPU Pod**).
2. **Pick a GPU** from the table in Step 0 (for example **A40 48 GB**). *On-Demand* is safer than *Spot/Interruptible*:
   a spot pod can be stopped in the middle of a run.
3. **Template:** choose an official **RunPod PyTorch** template (Ubuntu, CUDA 12.x, Python 3.10 or 3.11).
   The worker supports Python 3.10+. We install our own packages, so the exact PyTorch version does not matter.
4. Click **Edit Template / Customize** and set:
   - **Container Disk:** `50 GB` (temporary; wiped when the pod stops).
   - **Volume Disk:** `100 GB` for the 8B model (`150 GB` for the 27B model), mounted at **`/workspace`**.
     Everything we want to keep (code, model weights, virtual environments, results) goes here.
   - **Expose HTTP ports:** keep the defaults (Jupyter `8888`). You do **not** need to expose `8000`:
     the worker talks to vLLM inside the pod over `localhost`.
   - **Expose TCP ports:** `22` if you want to use SSH/SCP from your laptop (optional).
5. Click **Deploy** and wait until the pod shows **Running** (1–3 minutes).

---

## Step 2 — Open a terminal and check the GPU

On the pod card click **Connect**. You can use:

- **Jupyter Lab** → *File → New → Terminal* (easiest; also lets you upload/download files with the mouse), or
- **Web Terminal**, or
- **SSH** (the *Connect* dialog shows the exact `ssh root@... -p ...` command).

In the terminal run:

```bash
nvidia-smi                 # must show your GPU, e.g. "NVIDIA A40 ... 46068MiB"
python3 --version          # 3.10 or newer
df -h /workspace           # the volume you created (≈100G)
```

If `nvidia-smi` fails, the pod has no GPU attached: terminate it and deploy again.

---

## Step 3 — Make downloads persistent

Only `/workspace` survives a pod stop. Send all caches there, so the model (17 GB) and packages are not
downloaded again next time:

```bash
cat >> ~/.bashrc <<'EOF'
export HF_HOME=/workspace/hf                 # Hugging Face models (vLLM model + BERTScore model)
export PIP_CACHE_DIR=/workspace/pip-cache    # pip downloads
export HF_HUB_ENABLE_HF_TRANSFER=0
EOF
source ~/.bashrc
mkdir -p /workspace/hf /workspace/pip-cache

apt-get update && apt-get install -y tmux git nano curl jq
```

`tmux` lets the vLLM server keep running in the background while you use the same terminal for the worker.

> `~/.bashrc` lives on the container disk, so after a pod **stop/start** run the `cat >> ~/.bashrc ...`
> block and the `apt-get` line again (takes seconds). Everything under `/workspace` is still there.

---

## Step 4 — Get the code onto the pod

**Option A — git clone (recommended):**

```bash
cd /workspace
git clone https://github.com/Vigilume/VLM-worker-.git
cd /workspace/VLM-worker-
ls                          # you should see src/ scripts/ docs/ tests/ .env.example requirements.txt
```

If the repo is private, `git` asks for *Username* (your GitHub user) and *Password* (paste the token from Step 0).

**Option B — upload a zip:** on your PC zip the project folder (without `.venv`/`outputs`), then in Jupyter Lab
drag the zip into `/workspace` and run `cd /workspace && unzip VLM-worker-.zip`.

All following commands assume you are in **`/workspace/VLM-worker-`**.

---

## Step 5 — Install vLLM (GPU environment)

vLLM and the worker get **separate virtual environments**. vLLM brings its own large CUDA PyTorch; the worker
only needs a small CPU PyTorch for BERTScore. Keeping them apart avoids version conflicts.

```bash
python3 -m venv /workspace/venv-vllm
source /workspace/venv-vllm/bin/activate
pip install -U pip
pip install "vllm>=0.11.0"          # Qwen3-VL needs vLLM 0.11 or newer; ≈ 8-10 GB, 5-10 minutes
vllm --version                      # prints the installed version
deactivate
```

> If `pip install vllm` fails with a CUDA/driver error, pick a template with a newer CUDA (12.4+), or use the
> vLLM wheel that matches your CUDA as described on the vLLM installation page.

---

## Step 6 — Create and edit `.env`

Both programs read the same `.env` file.

```bash
cd /workspace/VLM-worker-
cp .env.example .env
nano .env                    # edit, then Ctrl+O Enter (save) and Ctrl+X (exit)
```

Settings to check (everything else can stay as it is):

| Variable | Value for this guide | Why |
| :--- | :--- | :--- |
| `QUEUE_MODE` | `local_json` | read jobs from a file, no RabbitMQ |
| `LOCAL_JOBS_FILE` | `./samples/sample_jobs.json` (Step 10A) or `./samples/my_jobs.json` (Step 10B) | the input job list |
| `LOCAL_EXIT_WHEN_DONE` | `true` | the worker exits after the last job |
| `RESULT_SENDER_MODE` | `local_file` | write results as files, no RabbitMQ |
| `LOCAL_RESULTS_DIR` | `./outputs/results` | where result JSON files go |
| `SHARED_STORAGE_ROOT` | `./samples/evidence` (or `/workspace/evidence`) | every clip/frame path in a job is relative to this folder |
| `VLLM_MODEL` | `Qwen/Qwen3-VL-8B-Instruct` | the model vLLM loads |
| `VISION_MODEL_NAME` | **same text as `VLLM_MODEL`** | the name the worker asks vLLM for; a mismatch gives HTTP 404 |
| `VLLM_BASE_URL` | `http://localhost:8000` | vLLM runs in the same pod |
| `VLLM_API_KEY` | `EMPTY` (no key) or any secret, e.g. `my-secret-123` | if set, the server and the worker use the same value |
| `ENABLE_THINKING` | `false` for `*-Instruct` models | `true` only for reasoning models (see Step 14) |
| `VLLM_DOWNLOAD_DIR` | `/workspace/hf` | keeps the model on the volume |
| `LOG_FORMAT` | `text` | readable logs (`json` for production) |

**If your GPU has 24 GB**, also set:

```ini
VLLM_MAX_MODEL_LEN=16384     # a 3 s chunk at 8 FPS is ~24 frames ≈ 11k tokens, so 16k is still enough
VLLM_MAX_NUM_SEQS=2
VLLM_GPU_MEM_UTIL=0.92
```

Keep `MAX_FRAMES_PER_CHUNK` (worker) **≤** `VLLM_MAX_IMAGES` (server). Both are 32 by default.

---

## Step 7 — Start the vLLM server (Layer 7)

Start it inside `tmux`, so it keeps running when you close the terminal:

```bash
tmux new -s vllm
# --- now you are inside tmux ---
source /workspace/venv-vllm/bin/activate
cd /workspace/VLM-worker-
bash scripts/start_vllm_server.sh .env 2>&1 | tee /workspace/vllm.log
```

The script prints the full command it runs (the API key is masked), for example:

```text
[start_vllm_server] vllm serve Qwen/Qwen3-VL-8B-Instruct --host 0.0.0.0 --port 8000 --dtype bfloat16
  --gpu-memory-utilization 0.90 --max-model-len 32768 --limit-mm-per-prompt {"image": 32} ...
```

The **first start downloads ≈17 GB** (5–15 minutes), then loads the model into the GPU (1–3 minutes).
It is ready when you see a line like `Application startup complete.` / `Uvicorn running on http://0.0.0.0:8000`.

Leave tmux running in the background: press **Ctrl+B**, then **D** (detach).
Useful tmux commands: `tmux ls` (list), `tmux attach -t vllm` (go back), and inside tmux **Ctrl+C** stops the server.

Check the server from the normal terminal:

```bash
curl -s -o /dev/null -w "health=%{http_code}\n" http://localhost:8000/health    # health=200 when ready
curl -s http://localhost:8000/v1/models -H "Authorization: Bearer EMPTY" | jq '.data[].id'
#  -> "Qwen/Qwen3-VL-8B-Instruct"   (use your key instead of EMPTY if you set VLLM_API_KEY)
nvidia-smi                                                                       # most VRAM is now used: normal
```

`health=000` means the server is not up yet (still downloading/loading), or it crashed. Look at
`tail -n 50 /workspace/vllm.log`.

---

## Step 8 — Install the worker (CPU environment)

Open a **second** shell (or stay in the normal one, outside tmux):

```bash
cd /workspace/VLM-worker-
python3 -m venv /workspace/venv-worker
source /workspace/venv-worker/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch, ≈ 200 MB
pip install -r requirements.txt                                      # pydantic, httpx, aio-pika, av, Pillow, bert-score ...
pip install -r requirements-dev.txt                                  # pytest (only for Step 9)
```

Why CPU PyTorch? BERTScore (Layer 9) runs on the **CPU on purpose**, so it never takes GPU memory from vLLM.

Download the BERTScore model once (≈1.4 GB, `roberta-large`, stored in `/workspace/hf`):

```bash
python -c "from bert_score import BERTScorer; BERTScorer(lang='en', rescale_with_baseline=True, device='cpu'); print('BERTScore ready')"
```

> Every time you open a new terminal for the worker, run `source /workspace/venv-worker/bin/activate` and
> `cd /workspace/VLM-worker-` first.

---

## Step 9 — Check everything before the real run

**9.1 Run the test suite (about 1 minute, no GPU needed):**

```bash
python -m pytest -q
# expected: "... passed, ... skipped"  and no "failed"
```

**9.2 Smoke-test the GPU server with the worker's own client:**

```bash
python scripts/check_vllm.py --env-file .env
```

Expected output (your numbers and text will differ; the answer is a real model description of a synthetic
picture with a red and a blue rectangle):

```text
vision : VLLM Qwen/Qwen3-VL-8B-Instruct @ http://localhost:8000
health : OK

Pass 1 (24 frames): 3100 ms, prompt=11000 completion=60 finish=stop
answer : Two rectangular shapes, one red and one blue, stand still ...

Pass 2 (text): 700 ms, prompt=300 completion=40
answer : ...
```

If you see `health : NOT READY`, go back to Step 7. If you see an HTTP error, check [Troubleshooting](#troubleshooting).

---

## Step 10 — Prepare the input

The input has two parts:

1. **Media files** (clips or images) inside `SHARED_STORAGE_ROOT`.
2. A **jobs file** (`LOCAL_JOBS_FILE`): a JSON list with one object per event, the same message the Backend
   would send through RabbitMQ.

### 10A — Quick demo with generated media (no files needed)

```bash
python scripts/make_sample_media.py
```

This writes synthetic clips and frames under `samples/evidence/` and `samples/sample_jobs.json` with 5 jobs:
a fight clip (9 s), a fall clip (7.2 s), a normal scene from 6 images, a job whose clip **does not exist**
(to show a `domain_error` result), and a **broken message** (to show the dead-letter file).
The clips are moving coloured shapes, so the model describes shapes, not people. This demo tests the pipeline,
not the description quality. Set `LOCAL_JOBS_FILE=./samples/sample_jobs.json` in `.env`.

### 10B — Your own clips

**1. Put the files on the pod**, under the storage root, one folder per camera zone (recommended):

```text
samples/evidence/
├── zone-lobby-01/
│   └── evt-1001.mp4
├── zone-corridor-02/
│   └── evt-1002.mp4
└── zone-parking-03/
    ├── frame_00.jpg
    └── frame_01.jpg
```

Ways to upload:

- **Jupyter Lab:** open the folder in the left file browser and drag the files in.
- **runpodctl** (no SSH needed): on your PC `runpodctl send evt-1001.mp4` prints a code; on the pod run
  `runpodctl receive <code>` inside the target folder.
- **SCP** (TCP 22 exposed): `scp -P <port> evt-1001.mp4 root@<pod-ip>:/workspace/VLM-worker-/samples/evidence/zone-lobby-01/`
- **From a URL:** `wget -O samples/evidence/zone-lobby-01/evt-1001.mp4 "<url>"`

```bash
mkdir -p samples/evidence/zone-lobby-01 samples/evidence/zone-corridor-02 samples/evidence/zone-parking-03
```

**2. Write the jobs file** `samples/my_jobs.json`:

```json
[
  {
    "event_id": "evt-1001",
    "event_type": "fight",
    "is_fight": true,
    "is_fall": false,
    "is_abandoned_object": false,
    "clip_path": "zone-lobby-01/evt-1001.mp4",
    "zone_id": "zone-lobby-01"
  },
  {
    "event_id": "evt-1002",
    "event_type": "fall",
    "is_fight": false,
    "is_fall": true,
    "is_abandoned_object": false,
    "clip_path": "zone-corridor-02/evt-1002.mp4",
    "zone_id": "zone-corridor-02"
  },
  {
    "event_id": "evt-1003",
    "event_type": "abandoned_object",
    "is_fight": false,
    "is_fall": false,
    "is_abandoned_object": true,
    "clip_path": "zone-corridor-02/evt-1003.mp4",
    "zone_id": "zone-corridor-02"
  },
  {
    "event_id": "evt-1004",
    "event_type": "normal_scene",
    "is_fight": false,
    "is_fall": false,
    "is_abandoned_object": false,
    "clip_path": null,
    "frame_paths": ["zone-parking-03/frame_00.jpg", "zone-parking-03/frame_01.jpg"],
    "zone_id": "zone-parking-03",
    "max_frames": 16
  }
]
```

Then set `LOCAL_JOBS_FILE=./samples/my_jobs.json` in `.env`.

**Rules for each job** (full contract: [`docs/VLM_CONTRACT.md`](./VLM_CONTRACT.md)):

| Field | Rule |
| :--- | :--- |
| `event_id` | required, unique; it becomes the result file name `outputs/results/<event_id>.json` |
| `event_type` | `"fight"`, `"fall"`, `"abandoned_object"` or `"normal_scene"` |
| `is_fight`, `is_fall`, `is_abandoned_object` | real JSON booleans `true` / `false` (not `"true"`, not `1`); at most one may be `true` |
| `clip_path` | **required for fight, fall, and abandoned_object**; relative to `SHARED_STORAGE_ROOT`; `.mp4/.avi/.mkv/.mov`; no `..` |
| `frame_paths` | for `normal_scene` without a clip; `.jpg/.jpeg/.png` |
| `zone_id` | optional; it is shown to the model and copied into the result |
| `max_frames` | optional cap for `frame_paths` (default `DEFAULT_MAX_FRAMES=16`) |

Check that your file is valid JSON before running: `jq . samples/my_jobs.json > /dev/null && echo OK`.

---

## Step 11 — Run the worker

Make sure vLLM is healthy (Step 7 `curl` gives `health=200`), then:

```bash
source /workspace/venv-worker/bin/activate
cd /workspace/VLM-worker-
python -m src.main --env-file .env
echo "exit code: $?"
```

What you will see, in order (shortened):

```text
INFO  src.main | starting VLM worker | queue_mode=local_json sender_mode=local_file vision=VLLM:Qwen/Qwen3-VL-8B-Instruct ...
INFO  src.merging.scorer | BERTScore preloaded | ...                    ← Layer 9 model loaded on CPU (≈20-60 s)
INFO  src.messaging.local_json_gateway | local jobs loaded | file=... jobs=3
INFO  src.messaging.receiver | consuming started
INFO  src.engine.worker_engine | job started | event_id=evt-1001 event_type=fight
INFO  src.media.loader | video probed | duration_s=12.0 fps=30.0 ...     ← Layer 3
INFO  src.preprocessing.preprocessors | video chunked | chunks=4 ...     ← Layer 4 (3 s windows)
INFO  src.inference.base | inference call | kind=vision prompt_tokens=11250 latency_ms=2900 ...
INFO  src.services.describer.service | chunk described | chunk_index=0 frames=24 ...   ← Layer 8, once per chunk
INFO  src.merging.merger | chunks merged | chunks=4 groups=2              ← Layer 9
INFO  src.services.summarizer.service | group summarized | group_index=0  ← Layer 10
INFO  src.engine.worker_engine | job finished | chunks=4 groups=2 latency_ms=14100 cost_usd=0.0
INFO  src.sender.local_file_sender | result written | path=.../outputs/results/evt-1001.json
...
INFO  src.messaging.receiver | receiver stopped | processed=3
exit code: 0
```

Meaning of the exit code: `0` = all jobs handled · `2` = configuration/startup problem (the message says which
variable, or `LOCAL_JOBS_FILE not found`) · `1` = unexpected crash.

Notes:

- Jobs are processed **one at a time**, in file order (production behaviour: `prefetch=1`).
- Each 3-second chunk is one GPU request, so a 60 s clip makes 20 Pass 1 requests plus a few Pass 2 requests.
  The `latency_ms` values in the log show the real speed of your GPU.
- If vLLM stops answering during a run, the worker **pauses, waits for `/health`, and retries the same job**
  (up to `MAX_DELIVERY_ATTEMPTS=3`). If it is still failing, the job gets an `infra_error` result.
- Press **Ctrl+C** to stop early: the current job is finished first, then the worker exits.

---

## Step 12 — Read the output

```bash
ls outputs/results/                                   # evt-1001.json  evt-1002.json  evt-1003.json
jq . outputs/results/evt-1001.json                    # whole result
jq -r '.status + "  " + .response_type + "  " + .event_id' outputs/results/*.json
jq -r .description outputs/results/evt-1001.json      # the timeline text only
cat outputs/dlq.jsonl 2>/dev/null                     # broken messages (only if there were any)
```

A successful result (this is a real file from a test run of the pipeline; with the real model the texts are real
descriptions of your clip):

```json
{
  "event_id": "evt-demo-fight-001",
  "event_type": "fight",
  "zone_id": "zone-lobby-01",
  "is_fight": true,
  "is_fall": false,
  "is_abandoned_object": false,
  "status": "ok",
  "response_type": "ok",
  "description": "[0.0s - 9.0s] Two people move across the lobby and then separate.",
  "segments": [
    { "group_index": 0, "event_type": "fight", "start_s": 0.0, "end_s": 9.0, "chunk_count": 3,
      "summary_text": "Two people move across the lobby and then separate.", "was_summarized_by_llm": true }
  ],
  "chunks": [
    { "chunk_index": 0, "group_index": 0, "event_type": "fight", "start_s": 0.0, "end_s": 3.0, "description": "..." },
    { "chunk_index": 1, "group_index": 0, "event_type": "fight", "start_s": 3.0, "end_s": 6.0, "description": "..." },
    { "chunk_index": 2, "group_index": 0, "event_type": "fight", "start_s": 6.0, "end_s": 9.0, "description": "..." }
  ],
  "model_version": "qwen3-vl-8b-instruct:v1",
  "error": null,
  "metadata": {
    "vision_provider": "VLLM", "vision_model": "Qwen/Qwen3-VL-8B-Instruct",
    "summary_provider": "VLLM", "summary_model": "Qwen/Qwen3-VL-8B-Instruct",
    "prompt_version": "v1", "clip_duration_s": 9.0, "total_chunks": 3, "merged_groups": 1,
    "merge_threshold": 0.65, "total_prompt_tokens": 43470, "total_completion_tokens": 100,
    "total_latency_ms": 2255.8, "total_estimated_cost_usd": 0.0, "processed_at_utc": "2026-12-17T20:24:48Z"
  }
}
```

How to read it:

| Field | Meaning |
| :--- | :--- |
| `chunks[]` | Pass 1: one description per **3-second** piece of the clip (`start_s`–`end_s`) |
| `segments[]` | Layer 9 joined neighbouring chunks that describe the same thing (BERTScore F1 ≥ 0.65); Pass 2 wrote one summary per group. `chunk_count` = how many chunks were joined |
| `description` | the final timeline: one line `[start - end] summary` per segment |
| `chunks[].group_index` | which segment each chunk belongs to |
| `metadata` | tokens, time, estimated cost (only if you set the `*_PRICE_PER_1M_TOKENS` variables) |

An **error** result has `status: "error"`, empty `segments`/`chunks`, and the reason in `error`:

| `response_type` | Meaning | Examples |
| :--- | :--- | :--- |
| `domain_error` | the **job** is bad; retrying will not help | file not found, path outside storage root, `fight` without `clip_path`, corrupted video, model name wrong (HTTP 404), API key wrong (HTTP 401) |
| `infra_error` | the **GPU server** failed 3 times in a row | vLLM down, out of memory, timeouts |

Messages that are not even valid JSON, or have no `event_id`, get **no result file**; they are written to
`outputs/dlq.jsonl` (the local version of the RabbitMQ dead-letter queue).

---

## Step 13 — Download the results

- **Jupyter Lab:** right-click `outputs/results` → *Download* (or zip first: `zip -r results.zip outputs/results`).
- **runpodctl:** on the pod `runpodctl send results.zip`, on your PC `runpodctl receive <code>`.
- **SCP:** `scp -P <port> root@<pod-ip>:/workspace/VLM-worker-/results.zip .`

---

## Step 14 — Run again or change settings

- **New clips:** add the files, add jobs to the jobs file, run Step 11 again. A result with the same `event_id`
  is overwritten.
- **Only the worker changes** (anything that is *not* `VLLM_*`): just run the worker again. vLLM keeps running.
- **Server settings change** (`VLLM_*`): `tmux attach -t vllm`, **Ctrl+C**, run the start command again, detach.

Common variations (edit `.env`):

| Goal | Change |
| :--- | :--- |
| Summaries (Pass 2) with Google Gemini | `SUMMARY_PROVIDER_TYPE=GEMINI`, `SUMMARY_MODEL_NAME=gemini-2.5-flash`, `GEMINI_API_KEY=<key>` |
| Also summarise one-chunk segments with the LLM | `SUMMARIZE_SINGLE_CHUNK_GROUPS=true` |
| Merge more / fewer chunks | lower / raise `MERGE_SIMILARITY_THRESHOLD` (default `0.65`) |
| Shorter / longer descriptions | `MAX_TOKENS` (default `512`) |
| Fewer frames per chunk (faster, cheaper) | `TARGET_FPS=4` (12 frames per 3 s chunk) |
| Reasoning ("thinking") model | `ENABLE_THINKING=true` and `VLLM_REASONING_PARSER=qwen3`; the thinking text is removed from the result |
| Production model | `VLLM_MODEL=Qwen/Qwen3.5-27B` and the same in `VISION_MODEL_NAME`, on an 80 GB GPU |
| Log cost | `INPUT_PRICE_PER_1M_TOKENS` / `OUTPUT_PRICE_PER_1M_TOKENS` (USD) |
| Production-style JSON logs | `LOG_FORMAT=json` |

**After a pod stop/start:** `/workspace` (code, venvs, models, results) is still there, but tmux sessions and
`~/.bashrc` changes are gone. Repeat Step 3 (the `.bashrc` block and `apt-get`), then Step 7 (start vLLM;
no download this time), then Step 11.

---

## Step 15 — Stop the pod (do not skip)

On the RunPod **Pods** page:

- **Stop:** the GPU is released and you stop paying for it. The `/workspace` volume is kept and billed at a small
  storage price, so next time you start where you left off.
- **Terminate:** deletes the pod **and the volume** (models, venvs, results). Download your results first.

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| vLLM log: `CUDA out of memory` / `No available memory for the cache blocks` | GPU too small for the settings | lower `VLLM_MAX_MODEL_LEN` (16384), `VLLM_MAX_NUM_SEQS=2`, or use a bigger GPU |
| vLLM log: `... is not supported` / unknown architecture | vLLM too old | `pip install -U "vllm>=0.11.0"` in `venv-vllm` |
| vLLM log: `No space left on device` | volume too small | bigger Volume Disk; check `HF_HOME`/`VLLM_DOWNLOAD_DIR` point to `/workspace/hf` |
| `curl .../health` → `000` | server not running/ready | `tmux attach -t vllm` or `tail /workspace/vllm.log` |
| Worker prints `inference provider not healthy; waiting` and does nothing | vLLM not ready | wait, or fix the server; set `STARTUP_HEALTH_TIMEOUT_S=600` to give up after 10 min (exit code 2) |
| Worker exits with code `2` and `Invalid worker configuration: - ...` | a `.env` value is wrong | the message lists every bad variable |
| Result `domain_error` with `HTTP 404` | `VISION_MODEL_NAME` ≠ the served model name | make it equal to `VLLM_MODEL` (or `VLLM_SERVED_MODEL_NAME`) |
| Result `domain_error` with `HTTP 401` | API keys differ | same `VLLM_API_KEY` for server and worker (both read `.env`) |
| Result `domain_error` with `HTTP 400 ... At most N image(s)` | worker sends more images than the server allows | keep `MAX_FRAMES_PER_CHUNK` ≤ `VLLM_MAX_IMAGES` |
| Result `domain_error`: `File not found` / `Path outside storage root` | wrong path in the job | paths are relative to `SHARED_STORAGE_ROOT`; check with `ls samples/evidence/<path>` |
| Result `domain_error`: `Corrupt video clip` / `No video stream found` | broken or audio-only file | re-encode: `ffmpeg -i in.mov -c:v libx264 out.mp4` |
| Result `infra_error ... after 3 attempts` | GPU server kept failing | look at `/workspace/vllm.log` around that time |
| Warning `model output truncated (finish_reason=length)` | answer longer than `MAX_TOKENS` | raise `MAX_TOKENS` |
| Job missing from `outputs/results/` | broken JSON or no `event_id` | look in `outputs/dlq.jsonl` |
| BERTScore download very slow / fails | network | run the Step 8 download command again; it resumes |
| `ModuleNotFoundError: src` | wrong folder or venv | `cd /workspace/VLM-worker-` and `source /workspace/venv-worker/bin/activate` |

**Test without a GPU:** `python scripts/run_fake_vllm.py --port 8000` starts a fake vLLM server that returns
canned text. With it you can run the whole pipeline (Steps 9–12) on any machine, even your laptop; only the
description quality is fake.

---

## Quick checklist

```text
[ ] Pod: 48 GB GPU, PyTorch template, Volume 100 GB at /workspace          (Step 1)
[ ] nvidia-smi OK                                                          (Step 2)
[ ] HF_HOME / PIP_CACHE_DIR on /workspace, tmux installed                  (Step 3)
[ ] Code in /workspace/VLM-worker-                                         (Step 4)
[ ] venv-vllm with vllm>=0.11.0                                            (Step 5)
[ ] .env: local_json + local_file, VISION_MODEL_NAME == VLLM_MODEL         (Step 6)
[ ] vLLM in tmux, curl /health -> 200                                      (Step 7)
[ ] venv-worker: CPU torch + requirements, BERTScore model downloaded     (Step 8)
[ ] pytest passes, scripts/check_vllm.py OK                                (Step 9)
[ ] Media in SHARED_STORAGE_ROOT + jobs file, jq says OK                   (Step 10)
[ ] python -m src.main --env-file .env  -> exit code 0                     (Step 11)
[ ] outputs/results/*.json checked, downloaded                            (Steps 12-13)
[ ] Pod STOPPED                                                            (Step 15)
```
