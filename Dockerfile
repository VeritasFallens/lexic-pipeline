# Accent Coach processing image: everything process_speaker.py needs, models baked in.
#   podman build -t accent-analyzer .        # CUDA 12.6 torch (default): runs on the CPU too, and on analyzer-server's GTX 1060
#   (Pascal, sm_61: CUDA 13 wheels dropped it). CPU-only and smaller: --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
#   GPU in the container: podman run --device nvidia.com/gpu=all ... (needs nvidia-container-toolkit's CDI spec on the host)
# Run (state lives in the mounted volumes, never in the image):
#   podman run --rm -v $PWD/data:/app/data -v $PWD/passage/v3run:/app/passage/v3run -v $PWD/collect/private:/app/collect/private \
#              accent-analyzer --pull --all-new --refresh-reports
FROM docker.io/mambaorg/micromamba:2.3.0-debian12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG MAMBA_DOCKERFILE_ACTIVATE=1
USER root
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates rsync openssh-client git && rm -rf /var/lib/apt/lists/*

# env 1: aligner -- MFA 3.4.2 (kaldi, openfst, sqlite CLI it shells out to) + parselmouth for formant scoring
RUN micromamba create -y -n aligner -c conda-forge python=3.12 pip montreal-forced-aligner=3.4.2 kaldi openfst sqlite ffmpeg numpy scipy && \
    micromamba clean -a -y && micromamba run -n aligner pip install --no-cache-dir praat-parselmouth==0.4.7 soundfile librosa
# env 2: ssl -- torch (CUDA 12.6 build), transformers for the charsiu frame model, openai-whisper for talk transcripts
RUN micromamba create -y -n ssl -c conda-forge python=3.12 pip ffmpeg numpy scipy && micromamba clean -a -y && \
    micromamba run -n ssl pip install --no-cache-dir --index-url ${TORCH_INDEX} --extra-index-url https://pypi.org/simple \
        torch==2.14.0 torchaudio==2.11.0 && \
    micromamba run -n ssl pip install --no-cache-dir transformers==5.17.0 openai-whisper==20250625 huggingface_hub soundfile

# the project tree the scripts expect (ROOT = /app); tools/ points at the image's micromamba
WORKDIR /app
COPY passage/ /app/passage/
COPY g1/ /app/g1/
COPY collect/*.py /app/collect/
COPY collect/public/ /app/collect/public/
COPY README.md /app/
# LibriSpeech native pool: reference percentiles and the chart frame
COPY test3/vowels.tsv /app/test3/vowels.tsv
RUN mkdir -p /app/tools/bin /app/data /app/collect/private && ln -s /bin/micromamba /app/tools/bin/micromamba && ln -s /opt/conda /app/tools/mamba && \
    rm -rf /app/passage/v3run && mkdir -p /app/passage/v3run
# MFA models from MFA's own model server (so the build needs nothing from a laptop): the multi-dialect english_mfa
# acoustic model and the english_us_mfa dictionary the scorer reads lexical sets from
ENV MFA_ROOT_DIR=/app/mfa
RUN micromamba run -n aligner mfa model download acoustic english_mfa && micromamba run -n aligner mfa model download dictionary english_us_mfa && \
    ls -la /app/mfa/pretrained_models/acoustic /app/mfa/pretrained_models/dictionary
# the scoring dictionary: MFA's english_us_mfa plus the project's few extra words
RUN cat /app/mfa/pretrained_models/dictionary/english_us_mfa.dict /app/passage/dict/supplement.dict > /app/passage/dict/english_us_mfa+supp.dict

# models baked in: the charsiu frame model + its feature extractor (HF cache) and whisper large-v3-turbo
ENV HF_HOME=/app/models/hf WHISPER_CACHE=/app/models/whisper MAMBA_ROOT_PREFIX=/opt/conda HF_HUB_DISABLE_TELEMETRY=1
RUN micromamba run -n ssl python -c "from huggingface_hub import snapshot_download as d; d('charsiu/en_w2v2_fc_10ms'); d('facebook/wav2vec2-base', allow_patterns=['*.json'])" && \
    micromamba run -n ssl python -c "import whisper, os; whisper.load_model('large-v3-turbo', device='cpu', download_root=os.environ['WHISPER_CACHE'])"

# TextGrid reader used by the gate and the scorer (kept as a late layer so the model layers above stay cached)
RUN micromamba run -n ssl pip install --no-cache-dir praatio==6.2.2 && micromamba run -n aligner pip install --no-cache-dir praatio==6.2.2

# python3 on PATH for the driver itself (it only needs the standard library)
RUN ln -sf /opt/conda/envs/aligner/bin/python /usr/local/bin/python3
VOLUME ["/app/data", "/app/passage/v3run", "/app/collect/private"]
ENTRYPOINT ["python3", "/app/passage/process_speaker.py"]
CMD ["--help"]
