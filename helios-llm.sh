#!/bin/bash
# Runs an open language model with vLLM on the Helios GH200 nodes.
# Usage on the Helios login node: ./helios-llm.sh check|download|start|status|stop <model file>
# A model file sets MODEL (Hugging Face repository, also the model name clients send), GPUS (1, or 4 for a whole node)
# and VLLM_FLAGS: vllm serve flags separated by spaces or line breaks, JSON values written without spaces.
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 check|download|start|status|stop <model file>"; exit 1; }
COMMAND=$1
MODEL_FILE=$(realpath "$2")
USER_SETTINGS=$(dirname "$0")/.env       # your own settings (see .env.example); sbatch passes them on to the jobs
[ ! -f "$USER_SETTINGS" ] || { set -a; source "$USER_SETTINGS"; set +a; }
source "$MODEL_FILE"
TIME=${TIME:-02:00:00}                   # server time limit, at most 48:00:00: TIME=08:00:00 ./helios-llm.sh start ...
DATA=$SCRATCH/helios-llm                 # image, weights, compile caches and job logs
WEIGHTS=$DATA/models                     # each model in $WEIGHTS/<organisation>/<repository>
# vLLM release pinned by digest; for a newer release change both lines.
VLLM_VERSION=v0.34.0
IMAGE=docker://vllm/vllm-openai@sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16
SIF=$DATA/images/vllm-openai-$VLLM_VERSION.sif
JOB=llm-${MODEL##*/}
JOB_ID_FILE=$(dirname "$0")/.job-$JOB   # id of the server job started from this folder

account() {  # GRANT from .env or the environment, otherwise your only grant with GH200 hours
  local all
  all=$(sacctmgr -nP show assoc user="$USER" format=account | sed -n 's/-gpu-gh200$//p' | sort -u)
  [ -n "$all" ] || { echo "no grant with GH200 hours: apply for one in the PLGrid portal" >&2; return 1; }
  if [ -z "${GRANT:-}" ]; then
    [ "$(echo "$all" | wc -l)" -eq 1 ] || { echo "several grants with GH200 hours: $(echo $all). Save the one to use: echo GRANT=<grant> >> $USER_SETTINGS" >&2; return 1; }
    GRANT=$all
  fi
  echo "$all" | grep -qx "$GRANT" || { echo "GRANT=$GRANT has no GH200 hours; yours: $(echo $all)" >&2; return 1; }
  echo "$GRANT-gpu-gh200"
}

submit() {  # <job name> <sbatch options...> <this script> <command>; the job runs this script again with that command
  local name=$1 acc; shift
  acc=$(account) || exit 1
  mkdir -p "$DATA/logs"
  sbatch --parsable -p plgrid-gpu-gh200 -A "$acc" --no-requeue -J "$name" -o "$DATA/logs/%x-%j.out" "$@" "$MODEL_FILE"
}

# Shows the job state every 5 s on one line until the job ends or, for a server, until it is ready.
# Ctrl+C stops only this view; the job keeps running.
follow() {  # <job id> <job log> [ready file]
  local id=$1 log=$2 ready=${3:-} st elapsed reason line
  trap 'echo; echo "👀 Stopped watching. Job $id keeps running."; exit 0' INT
  while read -r st elapsed reason < <(squeue -h -j "$id" -o '%T %M %R' 2> /dev/null) && [ -n "$st" ]; do
    [ -n "$ready" ] && [ -s "$ready" ] && { echo; return 0; }
    if [ "$st" = PENDING ]; then
      line="⏳ Job $id is waiting in the queue (${reason//[()]/}). Ctrl+C stops watching only."
    else
      line="🔄 Job $id running for $elapsed: $(tail -n 1 "$log" 2> /dev/null | tr -d '\r' | cut -c1-70)"
    fi
    printf '\r\033[K%s' "$line"
    sleep 5
  done
  echo
  [ -n "$ready" ] && [ -s "$ready" ] && return 0
  sleep 2  # let accounting record the end
  state=$(sacct -X -n -j "$id" -o State 2> /dev/null | head -1 | tr -d ' ')
  [ "$state" = COMPLETED ] && return 0
  echo "❌ Job $id ended: ${state:-unknown}. Log: $log"; tail -n 5 "$log" 2> /dev/null; return 1
}

repositories() {  # MODEL and the other Hugging Face repositories named in the flags, e.g. the "model" of --speculative-config
  echo "$MODEL"
  grep -o '"model":"[^"]*"' <<< "$VLLM_FLAGS" | cut -d'"' -f4 || true
}

case $COMMAND in
check)  # one line per requirement: OK, or FIX and what to do
  acc=$(account 2>&1) && echo "OK   Slurm account $acc" || echo "FIX  $acc"
  command -v apptainer > /dev/null && echo "OK   $(apptainer --version)" || echo "FIX  apptainer not found: ask the PLGrid helpdesk"
  # model size from Hugging Face and free space in $SCRATCH (hpc-fs columns used and limit, e.g. "871.00GiB 10.00TiB")
  space=$(hpc-fs 2> /dev/null | awk '$1 == "$SCRATCH" {print $2, $3}') || true
  { curl -sf "https://huggingface.co/api/models/$MODEL?blobs=true" || true; } | python3 -c 'import json, sys
model, space, token, settings = sys.argv[1:]
try:
    d = json.load(sys.stdin)
except ValueError:
    sys.exit("FIX  cannot read %s from Hugging Face: check the network and the name" % model)
need = sum(f.get("size", 0) for f in d["siblings"]) / 1e9 + 10  # weights plus the vLLM image
if d.get("gated") and not token:
    print("FIX  %s needs a token: accept its licence on huggingface.co, then add HF_TOKEN=<token> to %s" % (model, settings))
else:
    print("OK   %s on Hugging Face" % model)
u = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40}
if len(space.split()) == 2:
    used, limit = [float(x[:-3]) * u[x[-3:]] / 1e9 for x in space.split()]
    print("%s  $SCRATCH: %.0f GB free, the image and weights need about %.0f GB" % ("OK " if limit - used > need else "FIX", limit - used, need))' \
    "$MODEL" "$space" "${HF_TOKEN:+set}" "$USER_SETTINGS" || true ;;

download)  # a CPU-only job on a GH200 node: no GPU is used, and the image runs natively there
  id=$(submit "$JOB-download" -c 8 --mem=32G -t 03:00:00 "$0" job-download)
  echo "📥 Download job $id. Log: $DATA/logs/$JOB-download-$id.out"
  follow "$id" "$DATA/logs/$JOB-download-$id.out" && echo "✅ Image and weights are ready." ;;

start)  # waits for a running download job of this model, if there is one
  after=$(squeue -h -u "$USER" -n "$JOB-download" -o %i | head -1)
  [ -n "$after" ] || [ -d "$WEIGHTS/$MODEL" ] || { echo "Weights not found: run '$0 download $2' first."; exit 1; }
  resources=(--gres=gpu:1 -c 32 --mem=110000M)
  [ "$GPUS" -eq 1 ] || resources=(--gres=gpu:4 --exclusive --mem=0)
  id=$(submit "$JOB" "${resources[@]}" -t "$TIME" ${after:+--dependency=afterok:$after} "$0" job-serve)
  echo "$id" > "$JOB_ID_FILE"
  echo "🚀 Server job $id. Log: $DATA/logs/$JOB-$id.out"
  follow "$id" "$DATA/logs/$JOB-$id.out" "$DATA/runs/$id/ready" && "$0" status "$2" ;;

status)  # where the server job is, and once it is ready, the commands to connect from your own computer
  id=$(cat "$JOB_ID_FILE" 2> /dev/null) || true
  if [ -z "$id" ] || [ -z "$(squeue -h -j "$id" -o %i 2> /dev/null)" ]; then
    echo "⏹  No $JOB job is waiting or running."
    last=$(ls -t "$DATA/logs/$JOB"-[0-9]*.out 2> /dev/null | head -1) || true
    [ -z "$last" ] || echo "   Last log: $last"
    exit 0
  fi
  read -r state elapsed limit where <<< "$(squeue -h -j "$id" -o '%T %M %l %R')"
  run=$DATA/runs/$id
  if [ "$state" = PENDING ]; then
    echo "⏳ Job $id is waiting in the queue (reason: ${where//[()]/})."
    start=$(squeue -h --start -j "$id" -o %S)
    [ "$start" = N/A ] || echo "   Estimated start (often earlier): $start"
  elif [ ! -s "$run/ready" ]; then
    echo "⏳ Job $id is running on $where for $elapsed (limit $limit); the server is loading the model."
    echo "   Check again in a few minutes. Server log: $run/server.log"
  else
    read -r node port < "$run/ready"
    key=$(cat "$run/api-key")
    cat << EOF
✅ The server is ready (job $id on $node, running $elapsed of $limit).

1. On your own computer, open a tunnel and keep this terminal open:

   ssh -N -L 18000:$node:$port $USER@helios.cyfronet.pl

2. In a second terminal, send a test request:

   curl http://localhost:18000/v1/chat/completions \\
     -H "Authorization: Bearer $key" \\
     -H "Content-Type: application/json" \\
     -d '{"model": "$MODEL", "messages": [{"role": "user", "content": "Hello!"}]}'

3. In an application, use:

   address  http://localhost:18000/v1
   model    $MODEL
   key      $key   (also in $run/api-key)
EOF
  fi ;;

stop)
  id=$(cat "$JOB_ID_FILE" 2> /dev/null) || true
  [ -z "$id" ] || scancel "$id"
  echo "Stopped. Weights and the image stay in $DATA for the next start." ;;

job-download)
  mkdir -p "$DATA/images" "$WEIGHTS"
  # Image layers are unpacked in $SCRATCH: the default cache in $HOME fills it, and then Slurm rejects every job.
  export APPTAINER_CACHEDIR=$DATA/apptainer-cache APPTAINER_TMPDIR=$DATA/apptainer-tmp
  mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
  # mksquashfs sizes its buffers from the memory of the whole node, so cap it to fit this job
  [ -s "$SIF" ] || apptainer build --mksquashfs-args "-mem 4G -processors 8" "$SIF" "$IMAGE"
  # Weights are downloaded with the Python inside the image; HF_TOKEN is passed on for gated models.
  export APPTAINERENV_HF_HOME=$DATA/hf-home
  [ -z "${HF_TOKEN:-}" ] || export APPTAINERENV_HF_TOKEN=$HF_TOKEN
  for repository in $(repositories); do
    apptainer exec --cleanenv -B "$DATA" "$SIF" python3 -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])' "$repository" "$WEIGHTS/$repository"
    echo "$(date) ready: $repository ($(du -sh "$WEIGHTS/$repository" | cut -f1))"
  done ;;

job-serve)
  run=$DATA/runs/$SLURM_JOB_ID
  cache=$DATA/cache/$MODEL              # kernels compiled at the first start, reused by later starts
  mkdir -p -m 700 "$run"
  mkdir -p "$cache"/{home,xdg,vllm,triton,flashinfer,nv,cutedsl}
  # The server is reachable from the cluster network: every request needs this random key, and since vLLM checks
  # the key only under /v1, the filter below closes every other endpoint (e.g. /invocations, /pause).
  key=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
  (umask 077; echo "$key" > "$run/api-key")
  cat > "$run/only_v1.py" << 'EOF'
class OnlyV1:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and not scope["path"].startswith(("/v1/", "/health")):
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close"})
            await send({"type": "http.response.start", "status": 404, "headers": []})
            return await send({"type": "http.response.body", "body": b""})
        await self.app(scope, receive, send)
EOF
  until port=$(( 20000 + RANDOM % 20000 )); ! (echo > "/dev/tcp/127.0.0.1/$port") 2> /dev/null; do :; done
  # Tested memory share for vLLM: 92% of one card, 85% of each card of a whole node.
  memory=0.92
  [ "$GPUS" -eq 1 ] || memory=0.85
  # Repositories named in the flags point to their downloaded copies; the flags are split at spaces and line breaks.
  flags=${VLLM_FLAGS//\"model\":\"/\"model\":\"$WEIGHTS/}
  read -ra flags_list <<< "${flags//$'\n'/ }"
  # --cleanenv keeps only a minimal environment; variables are passed as APPTAINERENV_<NAME>.
  # TMPDIR: the job's short per-node path (a link into $SCRATCH); vLLM socket paths must stay under 108 characters.
  # VLLM_ENGINE_READY_TIMEOUT_S: the first start of a large model compiles kernels for over 10 minutes.
  export APPTAINERENV_VLLM_API_KEY=$key APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
    APPTAINERENV_TMPDIR=$TMPDIR APPTAINERENV_PYTHONPATH=$run APPTAINERENV_HF_HUB_OFFLINE=1 \
    APPTAINERENV_VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    APPTAINERENV_XDG_CACHE_HOME=$cache/xdg APPTAINERENV_VLLM_CACHE_ROOT=$cache/vllm \
    APPTAINERENV_TRITON_CACHE_DIR=$cache/triton APPTAINERENV_FLASHINFER_WORKSPACE_BASE=$cache/flashinfer \
    APPTAINERENV_CUDA_CACHE_PATH=$cache/nv APPTAINERENV_CUTE_DSL_CACHE_DIR=$cache/cutedsl
  # Defaults come before VLLM_FLAGS, so the same flag in the model file overrides them.
  apptainer exec --nv --cleanenv --home "$cache/home" -B "$SCRATCH" "$SIF" \
    vllm serve "$WEIGHTS/$MODEL" --served-model-name "$MODEL" --host 0.0.0.0 --port "$port" \
    --middleware only_v1.OnlyV1 --tensor-parallel-size "$GPUS" --gpu-memory-utilization "$memory" \
    "${flags_list[@]}" > "$run/server.log" 2>&1 &
  server=$!
  until curl -sf -m 2 "http://127.0.0.1:$port/health" > /dev/null; do
    kill -0 "$server" 2> /dev/null || { echo "The server stopped before it was ready:"; tail -20 "$run/server.log"; exit 1; }
    sleep 10
  done
  echo "$(hostname -s) $port" > "$run/ready"
  echo "$(date) ready on $(hostname -s):$port"
  wait "$server" ;;

*) echo "unknown command: $COMMAND"; exit 1 ;;
esac
