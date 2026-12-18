# Phase 9 Offline Voice (STT) Benchmark

Reproducible, strictly offline benchmark infrastructure for evaluating local Whisper transcription quality, Telugu/English/Tenglish accuracy, latency, and resource utilization using user-supplied local WAV files.

## Safety & Privacy Guarantees

- **No microphone capture:** Audio is never recorded from your microphone.
- **No external uploads:** Connects strictly to loopback `http://127.0.0.1:8178/v1` (or `[::1]`) via `freefall.audio.stt.LocalWhisper` (`trust_env=False`, `follow_redirects=False`).
- **Approved dataset containment:** All manifest `audio_path` values must be relative `.wav` paths confined inside `--audio-dir`. Path traversal (`..`), absolute paths, tilde paths, symlinks inside the dataset directory, and broad directories (`/` or `$HOME`) fail closed with `ApprovedAudioError`.
- **No git leaks:** `benchmarks/voice/audio/`, `benchmarks/voice/results/`, `benchmarks/voice/manifest.review.json`, WAV recordings, model binaries, and logs are ignored by `.gitignore`.
- **Production defaults untouched:** All `Config` defaults (`stt_local_timeout_s = 120.0`, `stt_early = "auto"`) and server flags stay unchanged unless explicitly isolated inside an experiment arm.

## Manifest Structure ([manifest.json](manifest.json))

The 25 planned utterances cover 5 categories (`5` per category): `telugu`, `english`, `code_switching` (Tenglish), `numbers_names`, and `short_command`. Every sample includes:

- `id`: Sample ID (`TE-01`..`TE-05`, `EN-01`..`EN-05`, `MX-01`..`MX-05`, `NN-01`..`NN-05`, `CM-01`..`CM-05`).
- `category`: Language/evaluation category (`telugu`, `english`, `code_switching`, `numbers_names`, `short_command`).
- `audio_path` / `filename`: Relative `.wav` path inside the approved audio directory.
- `ground_truth`: Expected reference transcript (NFC Unicode).
- `expected_language`: Expected Whisper ISO code (`te` or `en`).
- `expected_script`: `telugu`, `latin`, or `mixed`.
- `primary_metric`: `cer`, `wer`, or `exact_stop`.
- `expected_is_stop`: Whether Freefall's stop-word detector should stop an active task.
- `notes`: Evaluation focus for that sample.

## Supplying the 25 Approved WAV Files

1. Create a dedicated local folder inside the gitignored audio path:

   ```bash
   mkdir -p benchmarks/voice/audio
   ```

2. Record or export your 25 spoken utterances externally (without activating Freefall's microphone) as standard **uncompressed PCM16 WAV** files (`24 kHz` mono preferred; `16 kHz`, `44.1 kHz`, or `48 kHz` and stereo PCM16 are also accepted and automatically normalized/resampled to `16 kHz` mono before Whisper, max `120 s` per clip).
3. Save them as regular files (not symlinks) matching the manifest paths in `benchmarks/voice/audio/`:

   - **Telugu (`te`):** `TE-01.wav`, `TE-02.wav`, `TE-03.wav`, `TE-04.wav`, `TE-05.wav`
   - **English (`en`):** `EN-01.wav`, `EN-02.wav`, `EN-03.wav`, `EN-04.wav`, `EN-05.wav`
   - **Tenglish (`te` + English UI nouns):** `MX-01.wav`, `MX-02.wav`, `MX-03.wav`, `MX-04.wav`, `MX-05.wav`
   - **Numbers & Proper Names:** `NN-01.wav`, `NN-02.wav`, `NN-03.wav`, `NN-04.wav`, `NN-05.wav`
   - **Short Commands:** `CM-01.wav`, `CM-02.wav`, `CM-03.wav`, `CM-04.wav`, `CM-05.wav`

4. Confirm Git ignores your supplied WAVs cleanly:

   ```bash
   git status --short
   ```

## Starting Local `whisper-server` Manually

Run `whisper-server` strictly on loopback (`127.0.0.1:8178`) before running `run` or `early-stt`:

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

### 1. Validate Dataset Format & Path Safety Offline (No Server Required)

Check path confinement, file existence, compression, sample rate, channels, duration (`<= 120 s`), and non-silent energy (`> -55.0 dBFS`):

```bash
.venv/bin/python -m benchmarks.voice.runner validate \
  --audio-dir benchmarks/voice/audio \
  --allowed-root benchmarks/voice \
  --strict
```

### 2. Inspect WAVs and Review Ground Truths Before Scoring

Verify that your recordings match each reference transcript and mark `ground_truth_reviewed` cleanly into a local copy (`benchmarks/voice/manifest.review.json`, gitignored):

```bash
.venv/bin/python -m benchmarks.voice.runner review \
  --audio-dir benchmarks/voice/audio \
  --allowed-root benchmarks/voice \
  --interactive
```

Or approve after manually checking `manifest.json`:

```bash
.venv/bin/python -m benchmarks.voice.runner review \
  --audio-dir benchmarks/voice/audio \
  --allowed-root benchmarks/voice \
  --approve-ids ALL
```

### 3. Run Offline Transcription Benchmark (`en`, `te`, `auto`)

Evaluate each sample in its expected language (`expected`), or compare `te`, `en`, and `auto` side-by-side:

```bash
.venv/bin/python -m benchmarks.voice.runner run \
  --manifest benchmarks/voice/manifest.review.json \
  --audio-dir benchmarks/voice/audio \
  --allowed-root benchmarks/voice \
  --languages expected auto \
  --require-reviewed \
  --server-pid "$(pgrep -n whisper-server)" \
  --whisper-log benchmarks/voice/results/whisper-server.log
```

Outputs `results.json` and `report.md` inside `benchmarks/voice/results/run-<timestamp>/`.

### 4. Re-Score Existing Results After Ground-Truth Edits

No need to re-run slow CPU inference if you adjust a reference spelling after listening back:

```bash
.venv/bin/python -m benchmarks.voice.runner score \
  --results benchmarks/voice/results/run-YYYYMMDD-HHMMSS/results.json \
  --manifest benchmarks/voice/manifest.review.json \
  --require-reviewed
```

### 5. Inspect or Run Isolated Performance Experiments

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
     --allowed-root benchmarks/voice \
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
     --allowed-root benchmarks/voice \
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
     --allowed-root benchmarks/voice \
     --manifest benchmarks/voice/manifest.review.json \
     --require-reviewed
   ```
