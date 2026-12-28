# Dockerfile for the motif `find` RunPod serverless worker.
# Packages motif_discovery.py + lib_phmm, the fine-tuned Whisper embedding
# checkpoint, the trained L2 motif model, and the noise recording used for
# --noise-wav, so a job only has to hand over Google Drive file IDs.
#
# Build from the repo root (continuous_profile_hmm/), not this directory.
# RunPod pulls linux/amd64 -- on an Apple Silicon (arm64) dev machine a plain
# `docker build` produces an arm64 image that fails to pull on RunPod with
# "no matching manifest for linux/amd64", so always target amd64 explicitly
# and push straight from buildx (a cross-platform image can't be `docker
# load`-ed locally, only pushed):
#   docker buildx build --platform linux/amd64 \
#     -f serverless/runpod_worker/Dockerfile \
#     -t dkohlsdorf/motif-discovery:<tag> -t dkohlsdorf/motif-discovery:latest \
#     --push .

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# process() in lib_phmm/signals.py calls the CPU-side Whisper feature
# extractor once per 5120-sample window -- tens of thousands of times for
# a long recording (a 75,259-window file was observed OOM-killed, return
# code -9, on a MIG-sliced pod). Left unset, OpenBLAS/OMP/MKL each size
# their thread pool to every visible core on the host CPU (an EPYC 9554,
# 64c/128t), so a workload of many tiny per-window calls spends its time
# spinning up/tearing down huge thread pools instead of the ~0.1s of real
# work each one does -- glibc's per-thread malloc arenas are a well-known
# way for that churn to bloat RSS over exactly this many iterations,
# unrelated to actual data volume (the embeddings list itself is tiny:
# 75,259 x (1,128) float32 is ~38MB). Capped here since it's a container-
# wide setting these libraries only read once, at first use.
ENV OMP_NUM_THREADS=4
ENV MKL_NUM_THREADS=4
ENV OPENBLAS_NUM_THREADS=4

# Companion fix to the thread caps above: capping thread *count* doesn't
# stop glibc from handing each thread its own malloc arena the first time
# it allocates, and arenas aren't reclaimed when the thread pool tears
# down -- so RSS can still ratchet up across tens of thousands of
# spin-up/tear-down cycles even at 4 threads each. Forcing everything
# through one arena (the pre-glibc-2.10 default) trades a little
# allocator contention for bounded memory here, which is the right
# tradeoff for this single-process-per-window workload.
ENV MALLOC_ARENA_MAX=1

WORKDIR /app

# build-essential/g++/gcc: compiling lib_phmm's pybind11 C++ extensions.
# libsndfile1: torchaudio's sound backend. ffmpeg: the mono-conversion step
# in handler.py, and torchaudio/transformers' own audio decoding.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    gcc \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# torch/torchaudio/torchvision are pulled from the cu128 index specifically
# (rather than the base image's own build, or the default PyPI cu126 build)
# because newer GPU architectures (e.g. Blackwell) have no compiled kernels
# in the older builds, causing "no kernel image is available for execution
# on the device" on a RunPod pod with a newer card.
#
# Deliberately its own layer, before requirements.txt is even copied in:
# this is the slowest step in the whole build (multi-GB CUDA wheels), and
# Docker's layer cache invalidates a RUN the instant anything copied before
# it changes -- so if requirements.txt were copied first, every future
# dependency addition (e.g. openpyxl for annotate.py) would force a full
# torch reinstall even though torch itself never changed.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

COPY serverless/runpod_worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir runpod google-api-python-client google-auth

# Pre-download the Whisper-small base weights lib_phmm/model.py's
# lora_encoder() wraps, so a cold job doesn't stall on the HF Hub.
RUN python -c "from transformers import WhisperModel, WhisperProcessor; \
    WhisperProcessor.from_pretrained('openai/whisper-small'); \
    WhisperModel.from_pretrained('openai/whisper-small'); \
    print('Whisper small cached')"

# Same for the EmbeddingGemma2 base the --embedding-model gemma_* options
# load (audio tower only, LoRA + heads from model/ below). Pass an HF token
# as a build secret if the model is gated for your account:
#   docker buildx build --secret id=hf_token,env=HF_TOKEN ...
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN=$(cat /run/secrets/hf_token 2>/dev/null) python -c "from transformers import AutoConfig, AutoModel, AutoFeatureExtractor; \
    AutoConfig.from_pretrained('google/embeddinggemma-2'); \
    AutoModel.from_pretrained('google/embeddinggemma-2'); \
    AutoFeatureExtractor.from_pretrained('google/embeddinggemma-2'); \
    print('EmbeddingGemma2 cached')"

# Fine-tuned embedding/classification checkpoint (CONFIG['checkpoint_path']
# in lib_phmm/config.py is this same relative path, resolved against
# whatever the process's cwd is -- handler.py always runs motif_discovery.py
# with cwd=/app).
COPY model/wdp_whisper_emb_model_L2.pt ./model/wdp_whisper_emb_model_L2.pt
# EmbeddingGemma2 LoRA adapters + heads (lib_phmm.config.EMBEDDING_MODELS).
COPY model/wdp-embeddinggemma2-decoder_extended_balanced_noiseaug ./model/wdp-embeddinggemma2-decoder_extended_balanced_noiseaug
COPY model/wdp-embeddinggemma2-decoder_extended_balanced_noiseaug_hr ./model/wdp-embeddinggemma2-decoder_extended_balanced_noiseaug_hr
COPY model/wdp-embeddinggemma2-hp1k_balanced_noisecam_fixes_rate1 ./model/wdp-embeddinggemma2-hp1k_balanced_noisecam_fixes_rate1

# Trained L2 motif model + the --noise-wav recording, staged into
# serverless/runpod_worker/assets/ (see .gitignore) since /motif/ is
# excluded from this build context and the noise wav lives outside the
# repo entirely -- re-copy both there to refresh.
COPY serverless/runpod_worker/assets/phmm_l2.pkl ./motif/l2/phmm_l2.pkl
COPY serverless/runpod_worker/assets/naive_noise.wav ./assets/naive_noise.wav
# gemma_rate1's --noise-wav (handler.py's NOISE_WAVS): the camera noise
# collection, ~/Documents/audio/train/noise_concat.wav.
COPY serverless/runpod_worker/assets/noise_concat.wav ./assets/noise_concat.wav

# L2's candidate embeddings (motif_discovery.py train's candidates.pkl
# cache) -- the "extend" job mode's starting pool, grown with new candidates
# mined from a job's own recordings before retraining (see handler.py's
# handle_extend()/motif_discovery.py's extend-candidates subcommand).
COPY serverless/runpod_worker/assets/candidates.pkl ./motif/l2/candidates.pkl

# Records the rate the model was trained at, read back by find to resample
# both search and noise audio to match (see load_training_sample_rate() in
# motif_discovery.py). `train` writes this next to the model it produces;
# it's staged here because the packaged phmm_l2.pkl predates that.
COPY serverless/runpod_worker/assets/training_metadata.json ./motif/l2/training_metadata.json

# The same three L2 assets per EmbeddingGemma2 model (handler.py's
# BAKED_L2_DIRS), produced by `motif_discovery.py train --embedding-model
# <model>` on L2.csv/L2.wav -- an HMM/candidate pool only works in the
# embedding space it was built in. Their training_metadata.json records the
# embedding model, which find reads to embed search audio the same way.
COPY serverless/runpod_worker/assets/l2_gemma_noiseaug/ ./motif/l2_gemma_noiseaug/
COPY serverless/runpod_worker/assets/l2_gemma_noiseaug_hr/ ./motif/l2_gemma_noiseaug_hr/
# gemma_rate1's model comes from train-candidates on the L2 candidates plus
# regions mined from the 30-year dev subset, with the settings tuned in
# analysis_notebooks/ProfileHmmEndToEndTuning.ipynb (handler.py's
# EMBEDDING_MODEL_JOB_DEFAULTS); candidates.pkl is that same pool.
COPY serverless/runpod_worker/assets/l2_gemma_rate1/ ./motif/l2_gemma_rate1/

# Code last: everything above is large and rarely changes, so a code-only
# change rebuilds/pushes only these small layers instead of re-uploading
# Whisper + model + assets (>1GB).
# lib_phmm's checked-in profile_hmm.cpython-*.so /
# hierarchical_kmedian_dtw.cpython-*.so are macOS arm64 builds (see
# .dockerignore) and won't load here -- rebuilt below for this container's
# Linux/Python instead.
COPY motif_discovery.py .
COPY annotate.py .
# Imported directly by handler.py's build_and_upload_pvl_db() (not run as
# its own subprocess, unlike motif_discovery.py/annotate.py) to combine a
# run's annotated_motif_hits.csv files into pvl.db/pvl_annotated_audio.csv
# (and hotcoded.out/hotcoding_meta.json).
COPY pvl_feature_extractor.py .
COPY lib_phmm/ ./lib_phmm/

RUN cd lib_phmm && pip install --no-cache-dir -e . --no-build-isolation && cd ..

RUN python -c "import lib_phmm.profile_hmm as phmm; print('profile_hmm loaded')" && \
    python -c "import lib_phmm.hierarchical_kmedian_dtw as hkd; print('hierarchical_kmedian_dtw loaded')"

COPY serverless/runpod_worker/handler.py .

RUN mkdir -p /app/work

CMD ["python", "-u", "handler.py"]
