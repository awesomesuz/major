#!/usr/bin/env bash
# Downloads faster-whisper large-v3 into ./models with resume + auto-retry on stalls.
set -u
DEST="$(dirname "$0")/whisper_models/faster-whisper-large-v3"
BASE="https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main"
mkdir -p "$DEST"
for f in config.json preprocessor_config.json tokenizer.json vocabulary.json model.bin; do
  for attempt in $(seq 1 100); do
    # -C - resumes; speed-limit/time aborts a stalled connection so we can retry
    if curl -L -f -sS -C - --speed-limit 50000 --speed-time 60 -o "$DEST/$f.part" "$BASE/$f"; then
      mv "$DEST/$f.part" "$DEST/$f"; echo "OK $f"; break
    fi
    echo "retry $f (attempt $attempt, have $(du -m "$DEST/$f.part" 2>/dev/null | cut -f1) MB)"; sleep 3
  done
done
[ -f "$DEST/model.bin" ] && echo "MODEL_READY $DEST" || echo "MODEL_FAILED"
