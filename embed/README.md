# Embedding Pipeline (`embed/`)

Optional dense embedding pipeline for parsed `dutch-law-data` chunks. Full-text BM25 search works out of the box with zero GPU or API spend; use this module only if you want hybrid dense + lexical retrieval.

The pipeline reads chunk files produced by `parse/` (`.jsonl`, `.jsonl.gz`, or `.parquet` containing `chunk_id`, `doc_id`, `source`, and `text`) and writes compact Zstandard-compressed Parquet files (`chunk_id`, `doc_id`, `source`, `model`, `dim`, `embedding` as `float16` or `float32` fixed-size lists) directly consumable by `search/`.

## Corpus Sizes

Measured across the unpacked dumps in this repository:

| Corpus | Documents | Approx. Tokens | Typical Chunks (~500 tok) |
|---|---:|---:|---:|
| `bwb-current` | 22,377 | ~127M | ~255k |
| `eurlex` | 43,451 | ~401M | ~800k |
| `rechtspraak` | 982,587 | ~4.51B | ~9.0M |
| **Total** | **1,048,415** | **~5.04B** | **~10.1M** |

At `float16` and 1,024 dimensions, each chunk vector is 2 KiB (~510 MiB for `bwb-current`, ~20 GiB for the full ~10.1M-chunk corpus). Using Matryoshka truncation to 512 dimensions halves storage and RAM immediately.

## Model Presets (Dec 2026)

Run `python -m embed.worker --list-models` to print the registry from `embed/presets.py`. Every preset encodes the model's exact Hugging Face ID or API name, dimensions, and query/document prompt formatting.

| Preset | Model ID | Licence | Params | Ctx | Dims (Matryoshka) | Prompt Format (Query / Doc) | Benchmark Notes |
|---|---|---|---:|---:|---|---|---|
| `harrier-0.6b` *(default)* | `microsoft/harrier-oss-v1-0.6b` | MIT | 0.6B | 32k | 1024 | `Instruct: ...\nQuery: ` / raw | MTEB Multilingual v2: **69.0**. Best quality-per-dollar on single Spot GPUs and Apple Silicon. |
| `harrier-27b` | `microsoft/harrier-oss-v1-27b` | MIT | 27B | 32k | 5376 | `Instruct: ...\nQuery: ` / raw | **#1 open-weights** MTEB Multilingual v2 (**74.3**). Needs 80 GB VRAM; suited to `bwb-current` or targeted subsets. |
| `qwen3-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | Apache-2.0 | 0.6B | 32k | 1024..32 | `Instruct: ...\nQuery: ` / raw | Compact Matryoshka decoder model; flexible storage/latency trade-off. |
| `qwen3-4b` | `Qwen/Qwen3-Embedding-4B` | Apache-2.0 | 4B | 32k | 2560..32 | `Instruct: ...\nQuery: ` / raw | **#1 open-weights (1B–5B)** on MTEB Multilingual v2. Fits on a single 24 GB L4/A10G in BF16. |
| `qwen3-8b` | `Qwen/Qwen3-Embedding-8B` | Apache-2.0 | 8B | 32k | 4096..32 | `Instruct: ...\nQuery: ` / raw | Strong high-capacity Apache-2.0 option with Matryoshka truncation. |
| `jina-v5-small` | `jinaai/jina-embeddings-v5-text-small` | Apache-2.0 | 677M | 32k | 1024..32 | `Query: ` / `Document: ` | Qwen3-backbone retrieval model with asymmetric prefixes and Matryoshka dims. |
| `jina-v5-nano` | `jinaai/jina-embeddings-v5-text-nano` | Apache-2.0 | 239M | 32k | 768..32 | `Query: ` / `Document: ` | **#1 RTEB Multilingual (<500M)**. Fastest strong local option on laptops and CPU. |
| `voyage-4-nano` | `voyageai/voyage-4-nano` | Apache-2.0 | 340M | 32k | 2048/1024/512/256 | Voyage retrieval prefixes | Shares the **exact vector space** of Voyage 4 API models (`voyage-4-lite`, `voyage-4-large`). |
| `voyage-4-lite` | `voyage-4-lite` | API | — | 32k | 1024 (2048..256) | API `input_type` | $0.02/M standard, $0.013/M batch; 200M free starter tokens. |
| `voyage-4-large` | `voyage-4-large` | API | — | 32k | 1024 (2048..256) | API `input_type` | Flagship Voyage 4 MoE ($0.12/M standard, $0.08/M batch). Pairs with `voyage-4-nano` for cheap indexing + flagship query encoding. |
| `bge-m3` | `BAAI/bge-m3` | MIT | 567M | 8k | 1024 | raw / raw | Proven dense multilingual baseline (short 8k context). |

> **Voyage 4 shared-space pattern:** Embed the multi-billion-token corpus offline on Spot GPUs with open-weights `voyage-4-nano` (`--truncate-dim 1024`), then encode live user queries through `voyage-4-large` (same 1024-dim space) for pennies per thousand queries.

## Cost and Runtime Estimates

Throughput figures assume BF16/FP16 inference with `--batch-size 32` to `64` and average legal chunk length ~450–500 tokens. Spot GPU pricing reflects typical `eu-central-1` / `us-east-1` rates (`g6.xlarge` L4 at ~$0.25–$0.35/hr; `g5.xlarge` A10G at ~$0.35–$0.50/hr).

| Option | Assumed Throughput / Rate | `bwb-current` (127M tok) | `eurlex` (401M tok) | `rechtspraak` (4.51B tok) | Full Corpus (5.04B tok) |
|---|---|---:|---:|---:|---:|
| **AWS Batch Spot (`g6.xlarge` L4, `harrier-0.6b`)** | ~45k tok/s per GPU (~$0.30/hr) | ~47 GPU-min (~$0.25) | ~2.5 GPU-hr (~$0.75) | ~28 GPU-hr (~$8.50; ~2 hr on 16 GPUs) | ~31 GPU-hr (**~$9–$15**) |
| **AWS Batch Spot (`g6.xlarge` L4, `qwen3-4b`)** | ~9k tok/s per GPU (~$0.30/hr) | ~3.9 GPU-hr (~$1.20) | ~12.4 GPU-hr (~$3.75) | ~139 GPU-hr (~$42; ~9 hr on 16 GPUs) | ~155 GPU-hr (**~$47–$70**) |
| **Voyage 4 API (`voyage-4-lite`)** | $0.02/M std ($0.013/M batch; 200M free) | **$0** (within free tier) / $2.54 | $8.02 std ($5.21 batch) | $90.20 std ($58.63 batch) | **$101 std / $66 batch** |
| **Voyage 4 API (`voyage-4-large`)** | $0.12/M std ($0.08/M batch) | $15.24 std ($10.16 batch) | $48.12 std ($32.08 batch) | $541 std ($361 batch) | **$605 std / $403 batch** |
| **Local Apple Silicon (M2/M3/M4 MPS, `harrier-0.6b` or `jina-v5-nano`)** | ~4k–8k tok/s ($0 marginal cost) | **~4–9 hours ($0)** | ~14–28 hours ($0) | ~155–310 hours *(use Spot)* | *Use Spot GPUs* |

*Note on legal retrieval benchmarks (MLEB / RTEB):* For Dutch legislation and case law, dense vectors alone miss exact article numbers (`art. 6:162 BW`), ECLI citations, and rare statutory terms. Always combine dense search with BM25 via reciprocal rank fusion (RRF).

### Second-Stage Reranking

Once hybrid retrieval (BM25 + a 0.6B dense embedder) returns the top 50–100 candidate chunks, reranking those candidates at query time with a multilingual cross-encoder such as **`Qwen/Qwen3-Reranker-0.6B`** or **`Qwen/Qwen3-Reranker-4B`** (Apache-2.0, 32k context) typically delivers a larger precision gain on legal questions than upgrading the offline bi-encoder from 0.6B to 27B, at a tiny fraction of the indexing cost.

---

## Local & API Usage

### 1. Pipeline smoke test (zero ML dependencies)

```sh
python -m embed.worker \
  --mode dummy \
  --model harrier-0.6b \
  --input ./chunks/ \
  --output ./embeddings/
```

### 2. Local Apple Silicon (MPS), CUDA, or CPU

Install the optional embedding dependencies (`pip install -e ".[embed]"`), then run:

```sh
python -m embed.worker \
  --mode local \
  --model harrier-0.6b \
  --input ./chunks/bwb-current/ \
  --output ./embeddings/bwb-current/ \
  --batch-size 32 \
  --dtype float16
```

Existing non-empty output Parquet files are skipped automatically on rerun (pass `--overwrite` to force recomputation). For Matryoshka models, add `--truncate-dim 512`.

### 3. Voyage AI or OpenAI-compatible API

```sh
export VOYAGE_API_KEY="..."
python -m embed.worker \
  --mode api \
  --model voyage-4-lite \
  --truncate-dim 1024 \
  --input ./chunks/bwb-current/ \
  --output ./embeddings/bwb-current/
```

For a self-hosted vLLM / TEI / OpenAI-compatible server, pass `--api-url http://host:8000/v1/embeddings` and `--model qwen3-0.6b`.

---

## AWS Batch Spot GPU Pipeline

The Terraform / OpenTofu stack in `embed/terraform/` provisions:

- A private, encrypted S3 bucket with public access blocked and 1-day multipart / 7-day noncurrent version cleanup.
- An ECR repository keeping the 3 most recent worker images.
- Least-privilege IAM roles (no static access keys; uses your active AWS CLI / SSO profile).
- An AWS Batch Managed Spot GPU compute environment (`g6.xlarge` L4 primary + `g5.xlarge` A10G fallback, `SPOT_PRICE_CAPACITY_OPTIMIZED`, scaling from `min_vcpus = 0` to `var.max_vcpus`).
- A GPU job queue, job definition with automatic Spot-reclamation retries, 7-day CloudWatch logs, and optional AWS Budget alerts when `alert_email` is set.

Every S3 array child checks whether its target Parquet shard already exists in S3 before downloading or running inference, so Spot interruptions and retries are safe and idempotent.

### Step 1: Provision infrastructure

```sh
cd embed/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars (region, max_vcpus, optional alert_email)

tofu init
tofu plan
tofu apply
```

Capture the outputs:

```sh
BUCKET=$(tofu output -raw s3_bucket_name)
ECR_URL=$(tofu output -raw ecr_repository_url)
QUEUE=$(tofu output -raw batch_job_queue_name)
JOB_DEF=$(tofu output -raw batch_job_definition_name)
REGION=$(tofu output -raw aws_region)
cd ../..
```

### Step 2: Build and push the CUDA 12.4 worker image

```sh
aws ecr get-login-password --region "${REGION}" \
  | docker login --username AWS --password-stdin "${ECR_URL}"

docker buildx build --platform linux/amd64 \
  --build-arg PRELOAD_MODEL=harrier-0.6b \
  -f embed/Dockerfile \
  -t "${ECR_URL}:latest" \
  --push .
```

Omit `--build-arg PRELOAD_MODEL=...` if you prefer a smaller image that downloads model weights at container startup.

### Step 3: Shard chunks and upload to S3

```sh
python -m embed.batch make-manifest \
  --chunks-dir ./chunks/rechtspraak \
  --out-dir ./staging/rechtspraak-harrier \
  --s3-prefix runs/rechtspraak-harrier \
  --chunks-per-shard 25000 \
  --model harrier-0.6b

python -m embed.batch upload \
  --manifest-dir ./staging/rechtspraak-harrier \
  --bucket "${BUCKET}"
```

### Step 4: Submit the GPU array job and wait

```sh
JOB_ID=$(python -m embed.batch submit \
  --manifest-dir ./staging/rechtspraak-harrier \
  --bucket "${BUCKET}" \
  --job-queue "${QUEUE}" \
  --job-definition "${JOB_DEF}" \
  --job-name rechtspraak-harrier \
  --model harrier-0.6b \
  --dtype float16 \
  --batch-size 48 \
  | python -c "import json, sys; print(json.load(sys.stdin)['job_id'])")

python -m embed.batch wait --job-id "${JOB_ID}" --poll-interval 30
```

If any array children failed (for example after repeated Spot reclamations), rerun `embed.batch submit` with the same manifest: shards already uploaded to S3 are skipped immediately.

### Step 5: Collect Parquet embeddings locally

```sh
python -m embed.batch collect \
  --manifest ./staging/rechtspraak-harrier/manifest.jsonl \
  --bucket "${BUCKET}" \
  --out-dir ./embeddings/rechtspraak-harrier \
  --strict
```

### Step 6: Tear down AWS resources

Once embeddings are downloaded and verified locally, empty the bucket (or pass `-var="s3_force_destroy=true" -var="ecr_force_delete=true"`) and destroy the stack so no recurring S3 or ECR storage charges remain:

```sh
aws s3 rm "s3://${BUCKET}" --recursive
cd embed/terraform
tofu destroy -var="s3_force_destroy=true" -var="ecr_force_delete=true"
```
