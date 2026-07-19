# AI Music Video Generator

A local pipeline that turns song lyrics into an AI-generated music video. It segments lyrics into thematic sections, writes a video prompt for each section with an LLM, generates a video clip per section with a text-to-video diffusion model, stitches the clips together with crossfades, and merges the result with your audio track.

The app is a small Flask backend (`app.py`) plus a single-page vanilla JS/HTML frontend (`index.html` + `styles.css`) — no build step required.

## Features

- **Lyric segmentation** — three interchangeable algorithms:
  - `tf-idf` — splits lines by TF-IDF cosine similarity between consecutive lines
  - `semantic-change` — sentence-embedding + TextTiling-style depth scoring, self-calibrating threshold
  - `llm-based` — asks the local LLM to group lines by theme, with automatic fallback to `tf-idf` if the model output is invalid
  - Optional `{minutes:seconds}` timestamp mode for precise segment durations
- **Prompt generation** — a local LLM turns each lyric segment into a short visual scene description, with optional user style/context hints (auto-split into "scene" vs "style" by the model) and support for multiple clips per segment
- **Video generation** — a local text-to-video diffusion model renders a clip per unique prompt (duplicate prompts reuse the same clip)
- **Assembly** — clips are time-stretched to match segment durations, optionally normalized for motion energy (optical flow), and concatenated with crossfade transitions via ffmpeg
- **Audio merge** — the final video is muxed with your uploaded audio track

## Requirements

- Python 3.10.5 (as tested; other 3.10.x builds are likely fine)
- A CUDA GPU is strongly recommended. `app.py` will also run on Apple Silicon (MPS) or CPU, but:
  - 4-bit quantization (`bitsandbytes`) only kicks in on CUDA; MPS/CPU load the models at full precision, which is significantly slower and more memory-hungry
  - Video generation in particular is impractically slow on CPU
- Enough disk space for the models — see [Model setup](#model-setup) below

## Setup

1. Create and activate a virtual environment (recommended):
   ```bash
   python3.10 -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional but recommended) Pre-download the models — see below. If skipped, they'll be pulled from Hugging Face automatically on first use.
4. Start the backend:
   ```bash
   python app.py
   ```
   This serves the API at `http://localhost:5000`.
5. Open `index.html` in a browser (just double-click it, or serve it with any static file server). It talks to the API at `http://localhost:5000`, so keep the backend running.

## Model setup

The pipeline uses two local models, loaded lazily (only when their respective "Load" button is clicked in the UI) and swapped out of VRAM when not needed:

| Model | Purpose | Local path (default) | Fallback |
|---|---|---|---|
| Text-to-video diffusion (Wan2.1) | Video clip generation | `../wan2.1-t2v-1.3b` | Downloaded from Hugging Face on first use |
| LLM (Gemma) | Segment theming, prompt writing | `../gemma-4-E2B-it` | Downloaded from Hugging Face on first use |

Both paths are relative to `app.py` and point **outside** the repo by default (one directory up), so the multi-gigabyte weights don't end up inside the git working tree. If you already have the weights locally, either:

- place them at those exact relative paths, or
- edit `_wan_local_dir` and `_gemma_local_dir` near the top of `app.py` to point wherever you keep them.

If the local path isn't found, the app downloads the model automatically — the video model alone is on the order of tens of GB, so make sure the target drive has room, and adjust the path if you'd rather it land somewhere with more space.

> **Note:** double check the exact Hugging Face repo IDs in `app.py` (`load_wan_model()` / `load_model()`) match the model sizes/versions you actually intend to run before your first download — swap them out if you want a different size variant.

## Usage

The frontend walks through four tabs, each unlocking once the previous step is complete:

1. **Lyrics & Themes** — paste lyrics, set song length (or use per-line timestamps), pick a segmentation algorithm and threshold, and segment. Upload your audio track here too.
2. **Prompt Generation** — load the LLM, optionally add a style/context hint, and generate a video prompt per segment. Prompts are editable before moving on.
3. **Video Generation** — load the video model and generate a clip per unique prompt.
4. **Audio** — combine the clips (with optional optical-flow motion normalization) into one video, then merge in your audio track.

A "Run full pipeline" shortcut on tab 1 chains the whole process together.

## API endpoints

| Route | Method | Purpose |
|---|---|---|
| `/segment` | POST | Segment lyrics into themed groups |
| `/generate_prompts` | POST | Generate video prompts for segments |
| `/parse_hint` | POST | Split a user hint into context/style |
| `/model/load`, `/model/status`, `/model/progress` | POST/GET/GET (SSE) | Load & monitor the LLM |
| `/wan/load`, `/wan/status`, `/wan/progress` | POST/GET/GET (SSE) | Load & monitor the video model |
| `/generate_videos` | POST | Generate a clip per unique prompt |
| `/combine` | POST | Concatenate clips into one video |
| `/combine_audio` | POST | Merge audio into the combined video |

## Project structure

```
.
├── app.py            # Flask backend — segmentation, prompt gen, video gen, assembly
├── index.html         # Frontend UI
├── styles.css          # Frontend styling
├── requirements.txt    # Python dependencies
└── static/videos/       # Generated clips & combined videos (created at runtime)
```

## Known limitations

- Single-user, local-only design: the API has no auth and CORS is fully open, so it isn't meant to be exposed beyond `localhost`.
- Generated video/audio output under `static/videos/` isn't cleaned up automatically between runs.
- `requirements.txt` uses lower-bound version pins (`>=`); pin exact versions if you need a fully reproducible environment.
