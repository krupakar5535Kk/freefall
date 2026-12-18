# Phase 9 Offline Voice (STT) Benchmark

Reproducible, strictly offline benchmark infrastructure for evaluating local Whisper transcription quality, Telugu/English/Tenglish accuracy, latency, and resource utilization using user-supplied local WAV files.

## Safety & Privacy Guarantees

- **No microphone capture:** Audio is never recorded from your microphone.
- **No external uploads:** Connects strictly to loopback `http://127.0.0.1:8178/v1` (or `[::1]`) via `freefall.audio.stt.LocalWhisper` (`trust_env=False`, `follow_redirects=False`).
- **No git leaks:** `benchmarks/voice/audio/`, `benchmarks/voice/results/`, `benchmarks/voice/manifest.review.json`, WAV recordings, model binaries, and logs are ignored by `.gitignore`.
- **Production defaults untouched:** All `Config` defaults (`stt_local_timeout_s = 120.0`, `stt_early = "auto"`) and server flags stay unchanged unless explicitly isolated inside an experiment arm.

## Audio Preparation

Place your local PCM16 WAV files matching the IDs in `benchmarks/voice/manifest.json` under `benchmarks/voice/audio/` (or pass `--audio-dir /path/to/wavs`):

- Format: `16-bit PCM` WAV (`24 kHz` mono preferred to match `FreefallClient`'s `MicStreamer`; `16 kHz` or multi-channel PCM16 is normalized/resampled automatically by `freefall.audio`).
- Required filenames by default: `TE-01.wav`..`TE-05.wav`, `EN-01.wav`..`EN-05.wav`, `MX-01.wav`..`MX-05.wav`, `NN-01.wav`..`NN-05.wav`, `CM-01.wav`..`CM-05.wav`.

## Starting Local `whisper-server` Manually

Run `whisper-server` on loopback (`127.0.0.1:8178`) before running `run` or `early-stt`:

```bash
"$HOME/Library/Application Support/Freefall/whisper.cpp/build/bin/whisper-server" \
  --host 127.0.0.1 \
  --port 8178 \
  --inference-path /v1/audio/transcriptions \
  -l auto \
  -m "$HOME/Library/Application Support/Freefall/whisper-models/ggml-large-v3-turbo-q5_0.bin" \
  > benchmarks/voice/results/whisper-server.log 2>&1
```

## Workflow

### 1. Inspect WAVs and Review Ground Truths Before Scoring

Verify that your recordings match each sample ID and mark `ground_truth_reviewed` cleanly into a local copy (`benchmarks/voice/manifest.review.json`, gitignored):

```bash
.venv/bin/python -m benchmarks.voice.runner review \
  --audio-dir benchmarks/voice/audio \
  --interactive
```

Or review non-interactively after manually inspecting `manifest.json`:

```bash
.venv/bin/python -m benchmarks.voice.runner review \
  --audio-dir benchmarks/voice/audio \
  --approve-ids ALL
```

### 2. Run Offline Transcription Benchmark (`en`, `te`, `auto`)

Evaluate each sample in its expected language (`expected`), or compare `te`, `en`, and `auto` side-by-side:

```bash
.venv/bin/python -m benchmarks.voice.runner run \
  --manifest benchmarks/voice/manifest.review.json \
  --audio-dir benchmarks/voice/audio \
  --languages expected auto \
  --require-reviewed \
  --server-pid "$(pgrep -n whisper-server)" \
  --whisper-log benchmarks/voice/results/whisper-server.log
```

Outputs `results.json` and `report.md` inside `benchmarks/voice/results/run-<timestamp>/`.

### 3. Re-Score Existing Results After Ground-Truth Edits

No need to re-run slow CPU inference if you adjust a reference spelling after listening back:

```bash
.venv/bin/python -m benchmarks.voice.runner score \
  --results benchmarks/voice/results/run-YYYYMMDD-HHMMSS/results.json \
  --manifest benchmarks/voice/manifest.review.json \
  --require-reviewed
```

### 4. Inspect or Run Isolated Performance Experiments

Print the exact comparison configurations without running audio (`--plan-only`):

```bash
.venv/bin/python -m benchmarks.voice.runner experiment \
  --experiment all \
  --plan-only
```

Execute isolated comparisons (only once approved audio files are supplied):

1. **Threads (`-t 4` vs `-t 6`)**:

   ```bash
   .venv/bin/python -m benchmarks.voice.runner experiment \
     --experiment threads \
     --audio-dir benchmarks/voice/audio \
     --manifest benchmarks/voice/manifest.review.json \
     --require-reviewed \
     --whisper-bin "$HOME/Library/Application Support/Freefall/whisper.cpp/build/bin/whisper-server" \
     --model "$HOME/Library/Application Support/Freefall/whisper-models/ggml-large-v3-turbo-q5_0.bin"
   ```

2. **Encoder audio context (default `-ac 0` vs `-ac 768`)**:

   ```bash
   .venv/bin/python -m benchmarks.voice.runner experiment \
     --experiment audio-ctx \
     --audio-dir benchmarks/voice/audio \
     --manifest benchmarks/voice/manifest.review.json \
     --require-reviewed \
     --whisper-bin "$HOME/Library/Application Support/Freefall/whisper.cpp/build/bin/whisper-server" \
     --model "$HOME/Library/Application Support/Freefall/whisper-models/ggml-large-v3-turbo-q5_0.bin"
   ```

3. **Early transcription (`stt_early="off"` vs `stt_early="on"` release pause & mid-pause)**:

   ```bash
   .venv/bin/python -m benchmarks.voice.runner experiment \
     --experiment early-stt \
     --audio-dir benchmarks/voice/audio \
     --manifest benchmarks/voice/manifest.review.json \
     --require-reviewed
   ```
