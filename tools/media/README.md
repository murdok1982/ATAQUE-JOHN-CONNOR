# Media toolchain (documentation assets only)

This directory isolates the tooling used to derive the README media assets from the real source
files (PDF, MP4, M4A). It is **not** a runtime dependency and is never imported by
`src/john_connor/`.

| Component | Purpose |
| :--- | :--- |
| `imageio-ffmpeg` | ships a static `ffmpeg` binary for frame/audio extraction |
| `Pillow` | card composition, rounded corners, text badges |
| `NumPy` | waveform peak computation |
| `pdftoppm` (system) | renders page 1 of the technical report |

```bash
# Offline install of the media toolchain (cache only)
uv venv --python 3.12 --offline .media-venv
uv pip sync --offline --link-mode copy \
  --python .media-venv/bin/python tools/media/requirements.lock

# Rebuild every derived asset
.media-venv/bin/python scripts/build_media_assets.py \
  --report assets/media/ataque-john-connor-report.pdf \
  --video assets/media/john-connor-briefing.mp4 \
  --audio assets/media/hackear-la-ia-susurros-matematicos.m4a
```

Generated artifacts are reproducible: the synthetic diagrams are pure SVG text, the waveform is
computed from decoded PCM samples, and the video cards use fixed timestamps (00:03, 00:20, 05:00).
No synthetic metric or fake waveform is ever generated.
