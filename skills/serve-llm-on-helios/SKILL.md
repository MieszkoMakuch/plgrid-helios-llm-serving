---
name: serve-llm-on-helios
description: Use when asked to run or serve an open language model (LLM) with vLLM on the PLGrid Helios supercomputer at Cyfronet (NVIDIA GH200 nodes, Slurm, Apptainer), on one GH200 card or on a whole 4-card node, or when such a server fails to start.
---

# Serve a language model with vLLM on Helios (GH200)

You work from the user's computer and run every Helios command over ssh on the login node. The repository's script `helios-llm.sh` submits Slurm jobs for the heavy work; never download weights or run vLLM on the login node yourself.

## 1. Get access

Ask the user for their PLGrid login, then check that ssh works:

```bash
ssh <login>@helios.cyfronet.pl hostname
```

It prints a login node name (e.g. `login01`). If ssh asks a question (a new host key, a passphrase), ask the user to run this first `ssh` once in their own terminal. If it fails, the user has not finished the prerequisites in the PLGrid portal: an account, a team, a grant with GPU hours on Helios GH200, Helios access enabled under "Usługi", and an SSH key ([guide](https://guide.plgrid.pl/pl/portal-for-science/how-to-start/for_beginners)). Tell them exactly what is missing and stop.

## 2. Clone the repository on Helios

```bash
ssh <login>@helios.cyfronet.pl 'git clone https://github.com/MieszkoMakuch/plgrid-helios-llm-serving.git'
```

If the folder already exists, run `git -C plgrid-helios-llm-serving pull` instead. Steps 4, 5, 6 and 8 run in that folder; send each command like this:

```bash
ssh <login>@helios.cyfronet.pl 'cd plgrid-helios-llm-serving && ./helios-llm.sh check models/gemma-4-26b.env'
```

## 3. Choose the model file

- `models/gemma-4-26b.env`: Gemma 4 26B with FP8 weights on one card.
- `models/glm-5.3-flash.env`: GLM 5.3 Flash with 4-bit experts on a whole node (4 cards).
- Any other model: write a new file first, as described in "Another model" below.

The steps below use `models/gemma-4-26b.env`; use the chosen file in every command.

## 4. Check the setup

```bash
./helios-llm.sh check models/gemma-4-26b.env
```

Expect four lines starting with `OK` (Slurm account, apptainer, the model on Hugging Face, free space in `$SCRATCH`). Each problem is a line starting with `FIX`; fix it and run `check` again until all four are `OK`:

- `FIX  several grants with GH200 hours: ... Save the one to use: echo GRANT=<grant> >> ./.env`: ask the user which grant to use (never choose one yourself), then run that `echo` with their grant in place of `<grant>`. `.env` holds the user's own settings, is ignored by git, and `.env.example` lists them.
- `FIX  GRANT=... has no GH200 hours`: the grant in `.env` is wrong; ask the user for one of the listed grants and correct the `GRANT=` line in `.env`.
- `FIX  no grant with GH200 hours`: the user needs a grant (step 1); stop.
- `FIX  apptainer not found`: the user asks the PLGrid helpdesk; stop.
- `FIX  cannot read <model> from Hugging Face`: the `MODEL` name in the model file is wrong, or Hugging Face is unreachable; check the name on huggingface.co.
- `FIX  <model> needs a token`: the model has gated access (both example models are public). The user accepts its licence on huggingface.co, creates a token, and adds the line `HF_TOKEN=<token>` to `.env` in the clone themselves, then runs `chmod 600 .env`. Do not handle the token yourself.
- `FIX  $SCRATCH: ... GB free`: not enough space; tell the user (`hpc-fs` shows the quotas).

## 5. Download and start

```bash
./helios-llm.sh download models/gemma-4-26b.env
./helios-llm.sh start models/gemma-4-26b.env
```

`download` prints `Download job <id>. Log: <path>` (a CPU job that builds the vLLM image once and downloads the weights into `$SCRATCH/helios-llm`). `start` prints `Server job <id>`; it waits for the download through a Slurm dependency, so run it right away. Tell the user both job ids and that the server stops after 2 hours unless they ask for longer. If either command prints an `sbatch` error instead, show it to the user and look it up in the pitfalls file (step 6). Add a time limit or QOS only when the user asks: `TIME=08:00:00 ./helios-llm.sh start ...` (default 2 hours, at most 48:00:00), or `SBATCH_QOS=now` for one card (at most 12 hours, one such job per user; if `sbatch` answers `QOSMaxSubmitJobPerUserLimit`, another job of the user already has it, so start without it).

How long it usually takes once the download job runs: the image build, only the first time, about 30 to 45 minutes; weights a few minutes for a model of about 30 GB and up to about half an hour for about 200 GB. A second `download` of a model already on disk finishes in seconds.

## 6. Wait until the server is ready

```bash
./helios-llm.sh status models/gemma-4-26b.env
```

Run it about every 5 minutes. Two logs help (`<repository>` is the part of `MODEL` after `/`, `<id>` the job id):

- the job log `$SCRATCH/helios-llm/logs/llm-<repository>-<id>.out` (the download job's log has `-download` before the id);
- the vLLM log `$SCRATCH/helios-llm/runs/<id>/server.log`. While the server starts, `tail -n 20` of it shows the progress: `Model loading took ...` (weights in the card memory), `Available KV cache memory ...`, CUDA graph capture, and finally `Application startup complete.`

Read the first line of the output:

- `⏳ Job <id> is waiting in the queue (reason: ...)`: reason `Priority` or `Resources`, or `Dependency` while the download job runs; nothing to fix. The start time cannot be predicted; `squeue --me --start` gives only an estimate, and jobs often start much sooner. After 30 minutes of waiting, tell the user the estimate and ask whether to keep waiting.
- `⏳ Job <id> is waiting in the queue (reason: DependencyNeverSatisfied)`: the download failed. Read the download log, fix the cause, run `stop`, then `download` and `start` again.
- `⏳ Job <id> is running on <node> ...; the server is loading the model.`: vLLM is loading the model. On one card this takes a few minutes; the first start of a large model on a whole node takes 10 to 15 minutes while vLLM compiles kernels, and later starts reuse them. If the vLLM log shows no new lines for 20 minutes, read its last 50 lines.
- `⏹  No llm-<repository> job is waiting or running.` (with `Last log: <path>` below it): the server job has ended. `sacct -X -j <id> -o State` says why: `TIMEOUT` (the time limit passed; run `start` again), `CANCELLED` (after `stop`), or `FAILED` (the server did not start: read that log, which ends with the last lines of `server.log`, find the error in the table "Errors and fixes" at the end of this skill, fix it, and run `start` again; `start` alone is enough, it says so when the weights are missing). The cause is usually the first error above `Engine core initialization failed`, not that line itself; typical ones are `unrecognized arguments` (a flag this vLLM release does not know), `CUDA out of memory` or a KV cache that is too small for `--max-model-len` (the model does not fit: smaller context, FP8 weights or `GPUS=4`).
- `✅ The server is ready ...`: below it are the ssh tunnel command, a `curl` request, and the address, model name and key for applications.

## 7. Connect and test from the user's computer

Run these on the user's computer, not on Helios. Start the tunnel printed by `status` as a background process and keep it running (`<node>` and `<port>` change with every job):

```bash
ssh -N -L 18000:<node>:<port> <login>@helios.cyfronet.pl
```

If local port 18000 is taken, use another one (e.g. 18001) in the tunnel and in the URL. Then run the `curl` request exactly as `status` printed it: it already contains the key. Report success to the user only after all of these pass:

- the printed `curl` returns JSON with a non-empty reply in `choices[0].message.content`;
- `GET http://localhost:18000/v1/models` with the same `Authorization` header lists the `MODEL` value;
- the same requests without the `Authorization` header return HTTP 401;
- `http://localhost:18000/invocations` returns HTTP 404 (the script's filter closes every path outside `/v1`). Treat the API key as a secret: do not repeat it in the chat; give the user the path of the key file on Helios. For applications the user needs the address `http://localhost:18000/v1`, the model name (the `MODEL` value, e.g. `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`) and the key.

## 8. Stop

GPU hours count while the job runs, even with no requests. When the user is done:

```bash
./helios-llm.sh stop models/gemma-4-26b.env
```

It prints `Stopped.` Check that `squeue --me` no longer lists the server job and that `sacct -X -j <id> -o State` says `CANCELLED`, then stop the tunnel process you started. Stop only jobs and processes you started yourself: the user may have other jobs on Helios. Never kill `apptainer` or vLLM processes by hand; `stop` ends the job cleanly. If a download job is still waiting and the user no longer needs it, ask before cancelling it with `scancel <id>`. The image and weights stay in `$SCRATCH/helios-llm` for the next start (Helios deletes files older than 30 days there).

## Another model

Create `models/<name>.env` in the clone with three settings, like the two examples:

```bash
MODEL=<organisation>/<repository>   # on Hugging Face; clients also send this as the model name
GPUS=1                              # 1, or 4 for a whole node
VLLM_FLAGS='--reasoning-parser ... --tool-call-parser ...'
```

- **Size.** Weights take about 2 bytes per parameter in BF16 and 1 byte in FP8. One card has 96 GB and the server also needs room for the KV cache (the context of all requests in progress), so prefer an FP8 checkpoint. If the weights do not leave room on one card, use `GPUS=4`.
- **Flags** come from the model's recipe on https://recipes.vllm.ai (model cards can show outdated flags): reasoning and tool-call parsers and model-specific settings. The pinned image is vLLM 0.34.0; a flag it does not know stops the server with `unrecognized arguments`. Add `--max-model-len` only to set a context shorter than the model's own.
- **Format.** One string in single quotes; flags separated by spaces or line breaks; JSON values written without spaces and without quotes around them, e.g. `--speculative-config {"method":"mtp","num_speculative_tokens":2}`. A separate draft model is named by its repository, `"model":"<organisation>/<repository>"`: `download` fetches it and the server uses the local copy.
- **Set by the script:** host, port, model name, API key, `--tensor-parallel-size` (from `GPUS`) and `--gpu-memory-utilization` (0.92 on one card, 0.85 on a whole node). The same flag in `VLLM_FLAGS` overrides the script's value.

Then run steps 4 to 8 with the new file.

## Rules the script follows (keep them if you change it or write your own job)

- Image pinned by digest; the login node is x86_64 and the image is arm64, so it runs only on GH200 nodes. Image build with `--mksquashfs-args "-mem 4G -processors 8"`; build caches in `$SCRATCH`.
- Everything large in `$SCRATCH`: `$HOME` is small and above 90% full Slurm rejects every job. Compile caches and the container home (`--home`) in one folder per model, reused in place, never copied.
- `apptainer exec --nv --cleanenv`; every variable passed as `APPTAINERENV_<NAME>`, including `CUDA_VISIBLE_DEVICES`. `TMPDIR` is the job's `$TMPDIR` (a short path; `/dev/shm` is `noexec`).
- The server is reachable from the cluster network: a random API key passed through the environment, and `--middleware only_v1.OnlyV1` closes every path except `/v1/` and `/health`, because vLLM checks the key only under `/v1`.

Settings change; recheck with `scontrol show partition plgrid-gpu-gh200`, `sacctmgr show qos`, `hpc-grants`, `hpc-fs`.

## Helios facts
- Login: `ssh <login>@helios.cyfronet.pl` (x86_64, shared: editing and `sbatch` only). GPU nodes: 4 x GH200 per node, aarch64, 97 871 MiB per card, 72 cores and about 120 GB of RAM per card.
- Slurm account = grant plus suffix: `<grant>-gpu-gh200` (GPUs), `<grant>-cpu` (CPUs). Partition `plgrid-gpu-gh200`, at most 48 h.
- Billing: the time a job really runs. Up to 72 cores and about 120 GB per card cost the same as the card; a whole node is 4 GPU-hours per hour.
- `$HOME` is small; above 90% full Slurm rejects every job. `$SCRATCH` (Lustre) deletes files older than 30 days. `/dev/shm` is `noexec`. In a job, `$TMPDIR` is `/tmp/<job>/<node>`, a link into `$SCRATCH`.
- Nodes reach the internet (Hugging Face without a token for public models). Nothing outside the cluster can connect to a node; the login node can, so `ssh -L 18000:<node>:<port> <login>@helios.cyfronet.pl` works. `ssh` from the login node into a node is refused.
- vLLM checks the API key only under `/v1` (and a few other prefixes); `/invocations` serves the same inference without a key, so the script closes every path except `/v1/` and `/health`. vLLM's internal ports stay open on the cluster network.
- Queue: Slurm packs jobs onto nodes; a whole node waits until one node is completely free. Priority grows with job size, QOS and waiting time, and falls with your grant's recent use (fairshare, half-life 1 day). `squeue` shows only your own jobs. QOS `now` (`SBATCH_QOS=now ./helios-llm.sh start ...`): higher priority, at most 12 h, 1 card, one job per user at a time.

## Errors and fixes
| Exact error or symptom | Cause | Fix |
|---|---|---|
| "Storage quota of $HOME exceeded (over 90% full)" on `sbatch` | `apptainer pull` cached layers in `~/.apptainer` | `APPTAINER_CACHEDIR`, `APPTAINER_TMPDIR` in `$SCRATCH`; clean `~/.apptainer` |
| `mksquashfs command failed: exit status 137` (image build, OOM) | mksquashfs uses buffers and threads for the whole node, not the job | `apptainer build --mksquashfs-args "-mem 4G -processors 8"` |
| `ipc path "..." is longer than 107 characters` | `TMPDIR` under a long `$SCRATCH` path | the job's `$TMPDIR` (`/tmp/<job>/<node>`) |
| `failed to map segment from shared object` | `TMPDIR` in `/dev/shm` (`noexec`) | the job's `$TMPDIR` |
| `~/.humming`, `~/.tilelang`, `~/.cache/flashinfer`, `~/.nv` in `$HOME` | JIT libraries write into the container home | `--home <cache folder>/home` |
| a host variable is missing in the container | `--cleanenv` | `export APPTAINERENV_<NAME>=value` |
| `OSError: [Errno 30] Read-only file system: '/net/scratch/.../<other folder>'` | a compile cache copied from another folder keeps old absolute paths | never copy caches; reuse one folder in place |
| "Free memory on device ... is less than desired GPU memory utilization" | an earlier engine still holds the card | stop it with SIGTERM to its `apptainer` process; wait until `nvidia-smi --query-compute-apps=pid --format=csv,noheader` is empty |
| "Bus error", "Transport endpoint is not connected" | apptainer helper processes were killed | signal only the `apptainer` process |
| `vllm: error: unrecognized arguments: ...` | the flag does not exist in this vLLM release | flags from `vllm serve --help=all` of the same image |
| `ValueError: To serve at least one request with the model's max seq len (...) ... KV cache is needed, which is larger than the available KV cache memory` | weights leave too little memory | FP8 weights, smaller `--max-model-len`, or 4 cards |
| `RuntimeError: Engine core initialization failed. See root cause above.` | the real error is earlier in the log | read the lines above it |
