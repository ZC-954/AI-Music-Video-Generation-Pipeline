# Backend
# Lyric Segmenter + Gemma Prompt Generation + Wan Video Generation

from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import math, re, threading, json, time, gc, shutil, tempfile
from dataclasses import dataclass, asdict
from typing import Optional

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)
CORS(app)

# Progress event queue
# List of SSE events that the /model/progress stream drains.
_progress_events = []
_progress_lock = threading.Lock()

def push_event(data):
    with _progress_lock:
        _progress_events.append(json.dumps(data))

# Segment data model
@dataclass
class Segment:
    segment_id: int
    lines: list
    similarity_to_prev: Optional[float]
    duration_seconds: Optional[float]

# Helpers

# TF-IDF approach helpers
def tokenise(text):
    tokens = []
    for t in re.sub(r"[^a-z0-9\s]", " ", text.lower()).split():
        if t:
            tokens.append(t)
    return tokens

def term_frequency(tokens):
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    return tf

def compute_tfidf(docs):
    N = len(docs)
    df = {}
    tf_maps = []
    
    for tokens in docs:
        tf = term_frequency(tokens)
        tf_maps.append(tf)
        for term in tf:
            df[term] = df.get(term, 0) + 1
            
    tfidf_list = []
    for tf in tf_maps:
        tfidf_map = {}
        for term, freq in tf.items():
            tfidf_map[term] = freq * math.log((N + 1) / (df.get(term, 0) + 1))
        tfidf_list.append(tfidf_map)
        
    return tfidf_list

def cosine_similarity(a, b):
    dot = 0.0
    for k in a:
        dot += a[k] * b.get(k, 0.0)
        
    sum_sq_a = 0.0
    for v in a.values():
        sum_sq_a += v**2
    magA = math.sqrt(sum_sq_a)
    
    sum_sq_b = 0.0
    for v in b.values():
        sum_sq_b += v**2
    magB = math.sqrt(sum_sq_b)
    
    if magA * magB:
        return dot / (magA * magB)
    return 0.0

# Used for timestamp mode
def extract_timestamp(line):
    match = re.match(r"^\{(\d+):(\d+(?:\.\d+)?)\}\s*(.*)", line)
    if match:
        minutes = int(match.group(1))
        seconds = float(match.group(2))
        total_seconds = (minutes * 60) + seconds
        return total_seconds, (match.group(3)).lstrip()
    
    return None, line

# Used to get durations in timestamp mode
def get_segment_duration(group, next_group, song_duration_seconds):
    valid_ts = []
    for ln in group:
        if ln[0] is not None:
            valid_ts.append(ln[0])
    if valid_ts:
        start_time = min(valid_ts)
    else:
        start_time = 0.0
    if next_group is not None:
        next_valid = []
        for ln in next_group:
            if ln[0] is not None:
                next_valid.append(ln[0])
        if next_valid:
            next_start = min(next_valid)
        else:
            next_start = start_time
        return round(next_start - start_time, 2)
    if song_duration_seconds:
        return round(song_duration_seconds - start_time, 2)
    return None

# Initial lyric segmenter method - TF-IDF segmentation
# Splits by natural line breaks and then compares line by line to find groupings / breaks
def segment_lyrics(lyrics_text, split_threshold=0.15, song_duration_seconds=None, timestamps=False):
    verses = []
    
    # Parse blocks and extract timestamps
    for block in re.split(r"\n\s*\n", lyrics_text):
        if not block.strip():
            continue
            
        verse = []
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            
            if timestamps:
                timestamp, clean_line = extract_timestamp(line)
            else:
                timestamp = None
                clean_line = line
                
            verse.append((timestamp, clean_line))
            
        if verse:
            verses.append(verse)

    raw_segments = []
    for verse in verses:
        if len(verse) <= 2:
            raw_segments.append(verse)
            continue
            
        tokenised = []
        for clean_line in verse:
            tokenised.append(tokenise(clean_line[1]))
            
        vecs = compute_tfidf(tokenised)
        
        group = [verse[0]]
        for i in range(1, len(verse)):
            if cosine_similarity(vecs[i-1], vecs[i]) < split_threshold:
                raw_segments.append(group)
                group = [verse[i]]
            else:
                group.append(verse[i])
                
        if group:
            raw_segments.append(group)

    total_lines = 0
    for s in raw_segments:
        total_lines += len(s)
        
    if not timestamps:
        seconds_per_line = song_duration_seconds / total_lines

    all_segment_tokens = []
    for segment in raw_segments:
        segment_tokens = []
        for line in segment:
            tokens = tokenise(line[1])
            for t in tokens:
                segment_tokens.append(t)
        all_segment_tokens.append(segment_tokens)
        
    seg_vecs = compute_tfidf(all_segment_tokens)
    
    # Segment object creation
    segments = []
    for idx, group in enumerate(raw_segments):
        
        lines = []
        for line in group:
            lines.append(line[1])

        if idx == 0:
            sim = None
        else:
            sim = round(cosine_similarity(seg_vecs[idx-1], seg_vecs[idx]), 3)
        
        # Duration logic
        if timestamps:
            if idx < len(raw_segments) - 1:
                next_group = raw_segments[idx + 1]
            else:
                next_group = None
            duration = get_segment_duration(group, next_group, song_duration_seconds)
        else:
            duration = round(seconds_per_line * len(lines), 2)

        segments.append(Segment(idx+1, lines, sim, duration))
        
    return segments

# Semantic change segmentation
#
# Uses sentence embeddings and TextTiling-style depth scoring. 
#
# Window size = 2 as it was found that embeddings over two consecutive sentences generally produce
# higher boundary-detection scores than single-sentence embeddings.
# 
# Threshold is self-calibrating (µ + sensitivity·σ over depth scores) to adapt to different songs
#
# Returns a list of Segment dataclass objects like segment_lyrics() so no later stages are affected 
def segment_lyrics_semantic(
    lyrics_text,
    song_duration_seconds=None,
    timestamps=False,
    sensitivity=1.0,
):

    import numpy as np

    window_size = 2 

    all_lines = []
    for block in re.split(r"\n\s*\n", lyrics_text):
        if not block.strip():
            continue
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            if timestamps:
                ts, clean = extract_timestamp(line)
            else:
                ts, clean = None, line
            all_lines.append((ts, clean))

    if not all_lines:
        return []

    texts = []
    for clean_line in all_lines:
        texts.append(clean_line[1])
    n = len(texts)

    # Embed over two consecutive lines
    model = get_embed_model()

    windowed_texts = []
    for i in range(n):
        chunk = " ".join(texts[max(0, i - window_size + 1): i + 1])
        windowed_texts.append(chunk)

    embeddings = model.encode(
        windowed_texts,
        show_progress_bar=False,
        normalize_embeddings=True, 
    )

    # Build similarity curve
    sim_scores = []
    for i in range(n - 1):
        left = embeddings[max(0, i - window_size + 1): i + 1]
        right = embeddings[i + 1: min(n, i + 1 + window_size)]
        left_vec = left.mean(axis=0)
        right_vec = right.mean(axis=0)
        score = float(np.dot(left_vec, right_vec))
        sim_scores.append(score)

    # Depth scoring
    # Sensitivity is adjustable by the user (default = 1.0)
    depth_scores = []
    for i in range(len(sim_scores)):
        left_peak  = max(sim_scores[max(0, i - window_size): i], default=sim_scores[i])
        right_peak = max(sim_scores[i + 1: i + 1 + window_size], default=sim_scores[i])
        depth = (left_peak - sim_scores[i]) + (right_peak - sim_scores[i])
        depth_scores.append(depth)

    arr = np.array(depth_scores)
    threshold = arr.mean() + sensitivity * arr.std()
    boundary_gaps = set()
    for i, d in enumerate(depth_scores):
        if d >= threshold:
            boundary_gaps.add(i)

    raw_segments = []
    current = [all_lines[0]]
    for i in range(1, n):
        if (i - 1) in boundary_gaps:
            raw_segments.append(current)
            current = [all_lines[i]]
        else:
            current.append(all_lines[i])
    if current:
        raw_segments.append(current)

    total_lines = 0
    for s in raw_segments:
        total_lines += len(s)
    seconds_per_line = None
    if not timestamps and song_duration_seconds:
        seconds_per_line = song_duration_seconds / max(total_lines, 1)

    # Build Segment objects (identical dataclass to TF-IDF version)
    segments = []
    for idx, group in enumerate(raw_segments):
        lines = []
        for ln in group:
            lines.append(ln[1])

        if timestamps:
            if idx < len(raw_segments) - 1:
                next_group = raw_segments[idx + 1]
            else:
                next_group = None
            duration = get_segment_duration(group, next_group, song_duration_seconds)
        else:
            if seconds_per_line:
                duration = round(seconds_per_line * len(lines), 2)
            else:
                duration = None

        segments.append(Segment(idx + 1, lines, None, duration))

    return segments

# LLM-based segmentation 

# Ask model to group consecutive lyric lines by shared theme or meaning. 
# The model receives indexed lines and returns only segment boundaries (start/end indices). 

# Falls back to TF-IDF if the model output is invalid.
def segment_lyrics_llm(lyrics_text, song_duration_seconds=None, timestamps=False):
    
    lines_data = []
    for block in re.split(r"\n\s*\n", lyrics_text):
        if not block.strip():
            continue
        for line in block.splitlines():
            line = line.strip()
            if line:
                if timestamps:
                    ts, cl = extract_timestamp(line)
                else:
                    ts, cl = None, line
                lines_data.append((ts, cl))

    if not lines_data:
        return []

    total_lines = len(lines_data)
    indexed_lines = []
    for i, d in enumerate(lines_data):
        indexed_lines.append(f"{i}: {d[1]}")
    indexed_lyrics = "\n".join(indexed_lines)

    # Ask the model for segment boundaries only 
    system_prompt = (
        "You are a lyrics analyst. \n"
        "Group the following numbered lyric lines into consecutive thematic segments. \n"
        "Lines within a segment should share the same theme, subject, or meaning. \n"
        "Work through the lyrics in order — do not rearrange lines or split a line across segments.\n"
        "Output ONLY a valid JSON array. Each element must have exactly two fields:\n"
        '  "start": first line index of the segment (integer)\n'
        '  "end": last line index of the segment (integer, inclusive)\n\n'
        f"Segments must be in order and together must cover all lines from 0 to "
        f"{total_lines - 1}. No markdown, no explanation, only the JSON array."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": indexed_lyrics},
    ]

    # Get output
    output = _pipe(messages, max_new_tokens=512, do_sample=False)
    generated = output[0]["generated_text"]
    if isinstance(generated, list):
        content = generated[-1]["content"]
    else:
        content = generated

    # Strip markdown fences if the model added them
    content = re.sub(r"^```[a-z]*\n?", "", content.strip()).rstrip("`").strip()

    match = re.search(r'\[\s*\{.*?\}\s*\]', content, re.DOTALL)
    if not match:
        return segment_lyrics(lyrics_text, 0.15, song_duration_seconds, timestamps)

    try:
        raw_segs = json.loads(match.group(0))
    except json.JSONDecodeError:
        return segment_lyrics(lyrics_text, 0.15, song_duration_seconds, timestamps)

    # Validate output, sort it, and fill missing lyric gaps if needed 
    parsed = []
    for sj in raw_segs:
        try:
            start = max(0, min(int(sj["start"]), total_lines - 1))
            end = max(start, min(int(sj["end"]), total_lines - 1))
            parsed.append((start, end))
        except (KeyError, ValueError, TypeError):
            continue

    if not parsed:
        return segment_lyrics(lyrics_text, 0.15, song_duration_seconds, timestamps)

    parsed.sort(key=lambda x: x[0])

    # Walk through in order and absorb any gaps into the preceding segment so no lines are dropped
    filled = []
    cursor = 0
    for start, end in parsed:
        if start > cursor:
            if filled:
                filled[-1] = (filled[-1][0], start - 1)
            filled.append((start, end))
        else:
            filled.append((max(start, cursor), end))
        cursor = end + 1

    # Cover any lines the model missed
    if cursor <= total_lines - 1:
        if filled:
            filled[-1] = (filled[-1][0], total_lines - 1)
        else:
            filled.append((0, total_lines - 1))

    # Build Segment objects (like TF-IDF)
    seconds_per_line = None
    if not timestamps and song_duration_seconds:
        seconds_per_line = song_duration_seconds / max(total_lines, 1)

    segments = []
    for idx, (start, end) in enumerate(filled):
        group = lines_data[start:end + 1]
        lines = []
        for ln in group:
            lines.append(ln[1])

        if timestamps:
            if idx < len(filled) - 1:
                next_group = lines_data[filled[idx + 1][0]:filled[idx + 1][1] + 1]
            else:
                next_group = None
            duration = get_segment_duration(group, next_group, song_duration_seconds)
        else:
            if seconds_per_line:
                duration = round(seconds_per_line * len(lines), 2)
            else:
                duration = None

        segments.append(Segment(idx + 1, lines, None, duration))

    return segments

# LLM (lazy-loaded so we don't waste resources)
_pipe = None
_pipe_lock = threading.Lock()
_pipe_loading = False
_pipe_error = None

# Semantic embedding model
# all-MiniLM-L6-v2 chosen as it's lightweight and suitable for sentences and paragraphs
_embed_model = None
_embed_model_lock = threading.Lock()

def get_embed_model():
    global _embed_model
    
    if _embed_model:
        return _embed_model
    
    with _embed_model_lock:
        if _embed_model is None:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
    return _embed_model

def _clear_gemma_vram():
    # Delete the Gemma pipeline and free VRAM
    # Called after prompt generation
    global _pipe
    import torch
    
    if _pipe:
        del _pipe
        _pipe = None
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def _clear_wan_vram():
    # Delete the WAN pipeline and free VRAM 
    # Called after all clips are generated
    global _wan_pipe
    import torch

    if _wan_pipe:
        del _wan_pipe
        _wan_pipe = None
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

# Concatenate clip_paths with an xfade transition between each pair
# clip_durations - list of target clip durations
# transition_duration - length of the fade
def _concatenate_clips(clip_paths, out_path, clip_durations, transition_duration):
    import imageio_ffmpeg
    import subprocess

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    if len(clip_paths) == 1:
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", clip_paths[0], "-c", "copy", out_path],
            check=True, capture_output=True,
        )
        return out_path

    inputs = []
    for p in clip_paths:
        inputs += ["-i", p]

    # Build a chained xfade filter graph.
    # offset for each xfade = sum of all preceding clip durations after their own trims.
    # Each non-last clip has already been extended by transition_duration so clips overlap 
    # cleanly without shortening the total duration
    # This means the duration stored in clip_durations is the true file
    # duration, and we can use a simple running total
    filter_parts = []
    cumulative = 0.0
    prev_label = "0:v"

    for i in range(1, len(clip_paths)):
        cumulative += clip_durations[i - 1]
        offset = cumulative - i * transition_duration
        if i < len(clip_paths) - 1:
            out_label = f"xf{i}"
        else:
            out_label = "vout"
        filter_parts.append(
            f"[{prev_label}][{i}:v]xfade=transition=fade"
            f":duration={transition_duration}:offset={offset:.4f}[{out_label}]"
        )
        prev_label = out_label

    filter_complex = ";".join(filter_parts)

    subprocess.run(
        [
            ffmpeg_exe, "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-level:v", "4.0",
            "-movflags", "+faststart",
            "-an",
            out_path,
        ],
        check=True,
        capture_output=True,
    )
    return out_path

# WAN requires (num_frames - 1) % 4 == 0  (e.g. 17, 21, 25 etc...)
# Round n UP to the nearest compliant value.
def convert_to_wan_frames(n):

    remainder = (n - 1) % 4
    if remainder == 0:
        return n
    return n + (4 - remainder)

# Loop clip_path until it reaches target_seconds
# Uses ffmpeg stream_loop
# OLD METHOD TO EXTEND CLIPS BEFORE MULTI-CLIP AND SLOW
def _loop_clip_to_duration(clip_path, target_seconds, out_path):
    
    import subprocess
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe, "-y",
            "-i", clip_path,
            "-vf", "loop=loop=-1:size=32767:start=0",  
            "-t", str(target_seconds),
            "-r", "10",
            "-vsync", "cfr",
            "-an",           #
            "-c:v", "libx264",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-level:v", "4.0",
            "-movflags", "+faststart",
            out_path,
        ],
        check=True,
        capture_output=True,
    )
    return out_path

# Slow down clips to match target duration
# Uses ffmpeg's setpts filter to stretch video
# -r 10 and -vsync cfr, force constant frame rate output 
# This prevents compatibility errors with xfade filter_complex chains
def _slowdown_clip_to_duration(clip_path, target_seconds, clip_seconds, out_path):
    import subprocess
    import imageio_ffmpeg

    slowdown_factor = target_seconds / clip_seconds

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe, "-y",
            "-i", clip_path,
            "-vf", f"setpts={slowdown_factor:.6f}*PTS",
            "-r", "10",
            "-vsync", "cfr",
            "-an",
            "-c:v", "libx264",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-level:v", "4.0",
            "-movflags", "+faststart",
            out_path,
        ],
        check=True,
        capture_output=True,
    )
    return out_path

# Pending combine state to hold generated video clips and combine them later
# keys: run_folder_name, run_dir, clip_paths, clip_index_map, segment_durations, clip_durations, videos
_pending_combine = {}   
                        
_pending_combine_lock = threading.Lock()

# WAN video model (lazy-loaded) 
_wan_pipe         = None
_wan_pipe_lock    = threading.Lock()
_wan_pipe_loading = False
_wan_pipe_error   = None
_wan_progress_events = []
_wan_progress_lock   = threading.Lock()
_wan_local_dir    = "../wan2.1-t2v-1.3b"

_gemma_local_dir = "../gemma-4-E2B-it" 

def push_wan_event(data):
    with _wan_progress_lock:
        _wan_progress_events.append(json.dumps(data))

# Load Wan Model 
def load_wan_model():
    global _wan_pipe, _wan_pipe_loading, _wan_pipe_error

    try:
        import torch
        from diffusers import WanPipeline

        # Free Gemma VRAM after prompt generation is done
        _clear_gemma_vram()

        if os.path.isdir(_wan_local_dir):
            wan_source = _wan_local_dir
            push_wan_event({"type": "status", "message": "Loading Wan Model"})
        else:
            wan_source = "Wan-AI/Wan2.1-T2V-1.3B"
            push_wan_event({"type": "status", "message": "Local model not found - downloading from HuggingFace"})

        push_wan_event({"type": "status", "message": "Loading pipeline…"})
        wan = WanPipeline.from_pretrained(
            wan_source,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        wan.enable_model_cpu_offload()

        _wan_pipe = wan
        push_wan_event({"type": "wan_ready"})
    except Exception as e:
        _wan_pipe_error = str(e)
        push_wan_event({"type": "wan_error", "message": str(e)})
    finally:
        _wan_pipe_loading = False

# Load Prompt Generation Model (Gemma 4)
def load_model():
    global _pipe, _pipe_loading, _pipe_error
    try:
        import torch
        from transformers import pipeline, BitsAndBytesConfig

        if os.path.isdir(_gemma_local_dir):
            gemma_source = _gemma_local_dir
            push_event({"type": "status", "message": "Loading Gemma Model"})
        else:
            gemma_source = "google/gemma-4-E2B-it"
            push_event({"type": "status", "message": "Local model not found - downloading from HuggingFace"})

        if torch.cuda.is_available():
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs = {"quantization_config": qcfg}
            device_map = "auto"
        elif torch.backends.mps.is_available():
            model_kwargs = {"torch_dtype": torch.float16}
            device_map = {"": "mps"}
        else:
            model_kwargs = {"torch_dtype": torch.float32}
            device_map = {"": "cpu"}

        _pipe = pipeline(
            "text-generation",
            model=gemma_source,
            model_kwargs=model_kwargs,
            device_map=device_map,
        )
        push_event({"type": "model_ready"})
    except Exception as e:
        _pipe_error = str(e)
        push_event({"type": "model_error", "message": str(e)})
    finally:
        _pipe_loading = False

# Ask the model whether the user hint is contextually relevant to the segment lyrics
def is_hint_relevant(lines_str, user_style_hint):
    if not user_style_hint or _pipe is None:
        return False
    messages = [
        {
            "role": "system",
            "content": (
                "You decide if a visual detail directly relates to the specific subject or action described in these lyrics. "
                "Reply YES if the lyrics explicitly mention the subject, or if they contain a sound, behaviour, or property uniquely associated with it. "
                "Reply with only YES or NO."
            )
        },
        {
            "role": "user",
            "content": f"Lyrics:\n{lines_str}\nDetail: {user_style_hint}\nIs this detail relevant to the lyrics?"
        }
    ]
    output = _pipe(messages, max_new_tokens=5, do_sample=False)
    generated = output[0]["generated_text"]
    if isinstance(generated, list):
        answer = generated[-1]["content"].strip().upper()
    else:
        answer = generated.strip().upper()
    return answer.startswith("YES")

# Split a user hint into two sections using Gemma:
# - context_hint = scene/subject details  (e.g. "farm with a red barn")
# - style_hint = visual/artistic style  (e.g. "cartoony style")
# 
# Falls back to returning the raw hint unchanged in context_hint if Gemma fails to ensure functionality
def parse_user_hint(raw_hint):
    if not raw_hint or not raw_hint.strip():
        return {"context_hint": "", "style_hint": "", "raw_hint": raw_hint, "model_used": False}

    # Fallback return raw hint as context
    if _pipe is None:
        return {
            "context_hint": raw_hint.strip(),
            "style_hint": "",
            "raw_hint": raw_hint,
            "model_used": False,
        }

    # LLM split 
    system_prompt = (
        "You split a video hint into two parts.\n"
        "Use ONLY the raw video hint and DO NOT add any extra content.\n"
        "1. CONTEXT: scene or subject details (what is in the scene, objects, setting, characters).\n"
        "2. STYLE: visual or artistic style (animation style, lighting mood, colour palette, camera style).\n\n"
        "Reply with ONLY this exact format — no extra text:\n"
        "CONTEXT: <context detail>\n"
        "STYLE: <style detail>"
        "IF no STYLE or CONTEXT detail is provided reply <empty>"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": raw_hint.strip()},
    ]

    try:
        output = _pipe(messages, max_new_tokens=60, do_sample=False)
        generated = output[0]["generated_text"]
        if isinstance(generated, list):
            response_text = generated[-1]["content"].strip()
        else:
            response_text = generated.strip()

        context_hint = ""
        style_hint = ""
        
        for line in response_text.splitlines():
            line = line.strip()
            if line.upper().startswith("CONTEXT:"):
                context_hint = line[len("CONTEXT:"):].strip()
            elif line.upper().startswith("STYLE:"):
                style_hint = line[len("STYLE:"):].strip()

        # If the model produced nothing useful then fall back
        if not context_hint and not style_hint:
            context_hint = raw_hint.strip()

        return {
            "context_hint": context_hint,
            "style_hint": style_hint,
            "raw_hint": raw_hint,
            "model_used": True,
        }

    except Exception as e:
        return {
            "context_hint": raw_hint.strip(),
            "style_hint": "",
            "raw_hint": raw_hint,
            "model_used": False,
            "error": str(e),
        }

# Generates a video prompt for every segment
# Then gets the deduplicated list of unique prompts and the clip-index map for the video generation stage
def generate_video_prompts(segments_data, user_style_hint=""):
    if user_style_hint:
        parsed       = parse_user_hint(user_style_hint)
        context_hint = parsed.get("context_hint", "")
        style_hint   = parsed.get("style_hint", "")
    else:
        context_hint = None
        style_hint   = None

    # hint_cache stores whether the context_hint is relevant to that segment's lyrics
    # to avoid asking the model the same relevance question twice if two segments share identical content
    
    # prompt_cache stores the base prompt text without style hint
    # Avoids re-running the model when two segments have the same lyrics and the same hint relevance
    hint_cache = {}
    prompt_cache = {}

    results = []
    for seg in segments_data:
        if _pipe is None:
            results.append({**seg, "video_prompt": None, "video_prompts": None, "hint_applied": False})
            continue

        segment_id = seg.get("segment_id")
        lines = seg.get("lines", [])
        clip_count = int(seg.get("clip_count", 1))

        lines_str = "\n".join(lines)

        # Relevance check against context_hint, cached per segment_id for efficiency
        if segment_id not in hint_cache:
            hint_cache[segment_id] = is_hint_relevant(lines_str, context_hint)

        hint_applies = hint_cache[segment_id]
        if hint_applies:
            effective_hint = context_hint
        else:
            effective_hint = ""
        hint_applied = hint_applies or bool(style_hint)
        context_hint_applied = hint_applies

        if clip_count > 1:
            # Multi-clip - generate N distinct but thematically related prompts from lines
            video_prompts = _generate_multi_clip_prompts(
                lines, clip_count, effective_hint, style_hint
            )
            
            results.append({
                **seg,
                "video_prompt": video_prompts[0],
                "video_prompts": video_prompts,
                "hint_applied": hint_applied,
                "context_hint_applied": context_hint_applied,
            })
        else:
            # Single-clip - use the segment lines as the LLM input
            cache_key = (lines_str, hint_applies)
            if cache_key not in prompt_cache:
                if effective_hint:
                    hint_part = f" Visual context: {effective_hint}."
                else:
                    hint_part = ""
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a concise video prompt writer. "
                            "Reply with a literal scene description inspired by the lyrics provided. "
                            "If there is visual context you must incorporate it into the description. "
                            "The description should be 10 words or less. "
                            "No extra commentary."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Lyrics:\n{lines_str}{hint_part}"
                    }
                ]
                output = _pipe(messages, max_new_tokens=20, do_sample=False)
                generated = output[0]["generated_text"]
                if isinstance(generated, list):
                    base_prompt = generated[-1]["content"].strip()
                else:
                    base_prompt = generated.strip()
                base_prompt = base_prompt.split(".")[0].split("\n")[0].strip()
                prompt_cache[cache_key] = base_prompt

            base_prompt  = prompt_cache[cache_key]
            if style_hint:
                video_prompt = f"{base_prompt}, {style_hint}" 
            else: 
                video_prompt = base_prompt
            results.append({
                **seg,
                "video_prompt":  video_prompt,
                "video_prompts": None,
                "hint_applied":  hint_applied,
                "context_hint_applied": context_hint_applied,
            })

    # Build unique_prompts / clip_index_map by flattening multi-clip segments.
    # All prompts are deduplicated so if the same prompt text appears more than once only the first triggers a WAN generation 
    # Later ones reuse the same clip index.
    unique_prompts = []
    clip_index_map = []

    for seg in results:
        vps = seg.get("video_prompts")
        if vps:
            # Deduplicate multi-clip prompts and sub-prompts
            for vp in vps:
                if vp not in unique_prompts:
                    unique_prompts.append(vp)
                clip_index_map.append(unique_prompts.index(vp))
        else:
            vp = seg.get("video_prompt")
            if vp:
                # Deduplicate prompts
                if vp not in unique_prompts:
                    unique_prompts.append(vp)
                clip_index_map.append(unique_prompts.index(vp))

    return {"segments": results, "unique_prompts": unique_prompts, "clip_index_map": clip_index_map}

# Multi clip version of generate video prompts
# Ask the model for multiple distinct scene variations based on the segment's lyrics
def _generate_multi_clip_prompts(lines, clip_count, effective_hint, style_hint):
    
    lines_str = "\n".join(lines)
    if effective_hint: 
        hint_part = f" Visual context: {effective_hint}." 
    else:
        hint_part = ""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise video prompt writer. "
                f"Write exactly {clip_count} distinct visual scene descriptions inspired by the lyrics provided. "
                "Each clip should show a different angle, moment, or detail but stay thematically consistent with the lyrics. "
                "If there is visual context you must incorporate it into the description. "
                "Each description should be 10 words or less. "
                f"Reply with ONLY a JSON array of exactly {clip_count} strings. "
                "No extra text, no markdown, no commentary."
            ),
        },
        {
            "role": "user",
            "content": f"Lyrics:\n{lines_str}{hint_part}",
        },
    ]
    output = _pipe(messages, max_new_tokens=60 * clip_count, do_sample=False)
    generated = output[0]["generated_text"]
    if isinstance(generated, list):
        raw = generated[-1]["content"].strip()
    else:
        raw = generated.strip()

    # Strip markdown fences if model added them
    raw = re.sub(r"^```[a-z]*\n?", "", raw).rstrip("`").strip()

    try:
        prompts = json.loads(raw)
        if isinstance(prompts, list) and len(prompts) >= clip_count:
            cleaned_prompts = []
            for p in prompts[:clip_count]:
                cleaned_prompts.append(str(p).split("\n")[0].strip())
            prompts = cleaned_prompts
        else:
            raise ValueError("Wrong length")
    except Exception:
        # Repeat the first line for each slot
        if lines:
            fallback = lines[0]
        else:
            fallback = "abstract scene"
        prompts = [fallback] * clip_count

    # Append style suffix to each variation
    if style_hint:
        styled_prompts = []
        for p in prompts:
            styled_prompts.append(f"{p}, {style_hint}")
        prompts = styled_prompts

    return prompts

# Scan base_dir for existing video folders sub-folders
# Then get next run path and number
def _next_run_folder(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    
    existing = []
    for entry in os.listdir(base_dir):
        full_path = os.path.join(base_dir, entry)
        if os.path.isdir(full_path):
            m = re.fullmatch(r"video_(\d+)", entry)
            if m:
                existing.append(int(m.group(1)))
                
    run_number = max(existing, default=0) + 1
    run_dir = os.path.join(base_dir, f"video_{run_number}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir, run_number

# Routes

# First Tab
# Takes input lyrics and has all segmentation algorithm selection
# Returns a list of Segment objects as JSON for the frontend to render
@app.route("/segment", methods=["POST"])
def segment():
    data = request.json
    lyrics = data.get("lyrics", "")
    threshold = float(data.get("threshold", 0.15))
    song_duration_seconds = data.get("song_duration_seconds")
    timestamps = bool(data.get("timestamps", False))
    algorithm = data.get("algorithm", "tf-idf")
    
    # Semantic-change params (ignored by other algorithms)
    sensitivity = float(data.get("sensitivity", 1.0))

    if song_duration_seconds:
        song_duration_seconds = float(song_duration_seconds)

    if not lyrics.strip():
        return jsonify({"error": "No lyrics provided"}), 400

    # In timestamp mode every non-blank line must have a valid {m:ss} marker
    # If not give an error to prevent segmenter error
    if timestamps:
        for line in lyrics.splitlines():
            line = line.strip()
            if not line:
                continue
            ts, temp = extract_timestamp(line)
            if ts is None:
                return jsonify({"error": f"Timestamp parse error on line: \"{line}\"\nExpected format: {{1:23}} lyric text"}), 400

    try:
        if algorithm == "semantic-change":
            segs = segment_lyrics_semantic(
                lyrics, song_duration_seconds,
                timestamps=timestamps,
                sensitivity=sensitivity,
            )
        elif algorithm == "llm-based":
            if _pipe is None:
                return jsonify({"error": "Gemma model not loaded. Please load it on the Prompt Generation tab first."}), 400
            segs = segment_lyrics_llm(lyrics, song_duration_seconds, timestamps)
        else:
            # Default tf-idf
            segs = segment_lyrics(lyrics, threshold, song_duration_seconds, timestamps=timestamps)
    except Exception as e:
        return jsonify({"error": f"Segmentation error: {str(e)}"}), 400

    dict_segs = []
    for s in segs:
        dict_segs.append(asdict(s))

    return jsonify(dict_segs)

# On second tab, when user clicks generate prompts button
@app.route("/generate_prompts", methods=["POST"])
def gen_prompts():
    data = request.json
    segments_data = data.get("segments", [])
    user_style_hint = data.get("user_style_hint", "").strip()
    result = generate_video_prompts(segments_data, user_style_hint)
    return jsonify(result)

# On second tab if user types in a hint
@app.route("/parse_hint", methods=["POST"])
def parse_hint():
    data = request.json or {}
    raw_hint = data.get("user_style_hint", "").strip()
    if not raw_hint:
        return jsonify({"error": "No user_style_hint provided"}), 400
    result = parse_user_hint(raw_hint)
    return jsonify(result)

# Starts Gemma model load
@app.route("/model/load", methods=["POST"])
def model_load():
    global _pipe_loading, _pipe_error
    with _pipe_lock:
        if _pipe:
            return jsonify({"status": "already_loaded"})
        if _pipe_loading:
            return jsonify({"status": "loading"})
        _pipe_loading = True
        _pipe_error = None
    t = threading.Thread(target=load_model, daemon=True)
    t.start()
    return jsonify({"status": "loading_started"})

# One off checks for model status
@app.route("/model/status", methods=["GET"])
def model_status():
    if _pipe_error:
        return jsonify({"status": "error", "message": _pipe_error})
    if _pipe:
        return jsonify({"status": "ready"})
    if _pipe_loading:
        return jsonify({"status": "loading"})
    return jsonify({"status": "idle"})

# Display model loading status
@app.route("/model/progress")
def model_progress():
    # SSE stream of model status events.
    def generate():
        seen = 0
        # Keep streaming until model is done (ready or error) then a bit longer
        timeout = 300  # max 5 min
        start = time.time()
        
        while time.time() - start < timeout:
            with _progress_lock:
                new_events = _progress_events[seen:]
                seen += len(new_events)
                
            for ev in new_events:
                yield f"data: {ev}\n\n"
            # Stop streaming once model is ready or errored
            if _pipe or _pipe_error:
                # Flush remaining events then close
                time.sleep(0.3)
                with _progress_lock:
                    final = _progress_events[seen:]
                    seen += len(final)
                    
                for ev in final:
                    yield f"data: {ev}\n\n"
                break
            time.sleep(0.15)
            
    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

# Starts Gemma model load
@app.route("/wan/load", methods=["POST"])
def wan_load():
    global _wan_pipe_loading, _wan_pipe_error
    with _wan_pipe_lock:
        if _wan_pipe:
            return jsonify({"status": "already_loaded"})
        if _wan_pipe_loading:
            return jsonify({"status": "loading"})
        _wan_pipe_loading = True
        _wan_pipe_error = None
    t = threading.Thread(target=load_wan_model, daemon=True)
    t.start()
    return jsonify({"status": "loading_started"})

# Same concept as gemma
@app.route("/wan/status", methods=["GET"])
def wan_status():
    if _wan_pipe_error:
        return jsonify({"status": "error", "message": _wan_pipe_error})
    if _wan_pipe:
        return jsonify({"status": "ready"})
    if _wan_pipe_loading:
        return jsonify({"status": "loading"})
    return jsonify({"status": "idle"})

# Same concept as gemma
@app.route("/wan/progress")
def wan_progress():
    # SSE stream of WAN load status messages.
    def generate():
        seen = 0
        timeout = 600 
        start = time.time()
        
        while time.time() - start < timeout:
            with _wan_progress_lock:
                new_events = _wan_progress_events[seen:]
                seen += len(new_events)
                
            for ev in new_events:
                yield f"data: {ev}\n\n"
                
            if _wan_pipe or _wan_pipe_error:
                time.sleep(0.3)
                with _wan_progress_lock:
                    final = _wan_progress_events[seen:]
                    
                for ev in final:
                    yield f"data: {ev}\n\n"
                break
            time.sleep(0.3)
            
    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# Third tab
# Used when generate videos button is clicked
# Generates an Mp4 clip for each unique segment
# 
# Each run creates static/videos/video_N/ and all clips for that run are stored there
#
# Once done unload Wan from VRAM
@app.route("/generate_videos", methods=["POST"])
def generate_videos():
    import imageio, numpy as np, torch

    data = request.json
    prompts = data.get("prompts", [])
    clip_index_map = data.get("clip_index_map", None) # Used to build final concat order so repeated segments reuse their clip
    segment_durations = data.get("segment_durations", None) # Target clip lengths for each segment 
    clip_durations = data.get("clip_durations", None) # Used for Wan duration for potentially shorter segments

    if not prompts:
        return jsonify({"error": "No prompts provided"}), 400
    if _wan_pipe is None:
        return jsonify({"error": "WAN model not loaded"}), 400

    # Create the run folder before streaming begins
    run_dir, run_number = _next_run_folder("static/videos")
    run_folder_name = f"video_{run_number}"

    NEGATIVE_PROMPT = (
        "blurry, low quality, distorted, text, "
        "ugly, deformed, noisy, grainy, overexposed"
    )

    def generate():
        videos = []
        clip_paths = {} # Maps unique-prompt index to file path on disk
        total = len(prompts)
        
        for idx, prompt in enumerate(prompts):
            event_start = json.dumps({
                "type": "start", "prompt": prompt,
                "index": idx, "total": total, "run": run_number,
            })
            yield f"data: {event_start}\n\n"
            try:
                torch.cuda.empty_cache()
                # Compute num_frames from the target clip duration and then convert to compliant Wan value
                if clip_durations and idx < len(clip_durations):
                    clip_dur = clip_durations[idx]
                else:
                    clip_dur = None
                if clip_dur:
                    num_frames = convert_to_wan_frames(round(clip_dur * 10))
                else:
                    num_frames = 33
                with torch.inference_mode():
                    output = _wan_pipe(
                        prompt=f"{prompt}. Do NOT generate any copyrighted or explicit images.",
                        negative_prompt=NEGATIVE_PROMPT,
                        height=480,
                        width=832,
                        num_frames=num_frames,
                        num_inference_steps=25,
                        guidance_scale=6.0,
                        generator=torch.Generator(device="cpu").manual_seed(42),
                    )
                frames = output.frames[0]
                clip_name = f"clip_{idx}.mp4"
                out_path = os.path.join(run_dir, clip_name)
                filename = f"{run_folder_name}/{clip_name}" # Relative path used in URLs - video_R/clip_N.mp4
                
                frames_arrays = []
                for f in frames:
                    frames_arrays.append(np.array(f))
                    
                imageio.mimsave(
                    out_path,
                    frames_arrays,
                    fps=10,
                    quality=8,
                    macro_block_size=1,
                )
                
                # Free VRAM
                gc.collect()
                torch.cuda.empty_cache()
                clip_paths[idx] = out_path
                videos.append({"prompt": prompt, "filename": filename})
                
                event_done = json.dumps({
                    "type": "done", "prompt": prompt,
                    "index": idx, "filename": filename,
                })
                yield f"data: {event_done}\n\n"
                
            except Exception as e:
                event_err = json.dumps({
                    "type": "error", "prompt": prompt,
                    "index": idx, "message": str(e),
                })
                yield f"data: {event_err}\n\n"

        # Unload Wan once clips are generated as /combine doesn't need it
        yield f"data: {json.dumps({'type': 'status', 'message': 'Freeing model memory...'})}\n\n"
        _clear_wan_vram()

        # Keep clip state so /combine can access it without having to re-send clip data
        with _pending_combine_lock:
            _pending_combine.update({
                "run_folder_name": run_folder_name,
                "run_dir": run_dir,
                "clip_paths": clip_paths,
                "clip_index_map": clip_index_map,
                "segment_durations": segment_durations,
                "clip_durations": clip_durations,
                "videos": videos,
            })

        # Write a text file of segments and segment clips
        # Used for debugging
        segments_path = os.path.join(run_dir, "segments.txt")
        with open(segments_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(videos, indent=2))

        yield f"data: {json.dumps({'type': 'all_done', 'videos': videos, 'run_folder': run_folder_name})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# Fourth Tab
# Used when user clicks combine clips
# Runs clip extension (slowdown), optional optical flow normalization, concatenation
@app.route("/combine", methods=["POST"])
def combine():
    data = request.json or {}
    use_optical_flow = bool(data.get("optical_flow", False))

    # Read the clip state persisted by /generate_videos    
    with _pending_combine_lock:
        state = dict(_pending_combine)

    if not state:
        return jsonify({"error": "No clips available. Generate videos first."}), 400

    run_folder_name = state["run_folder_name"]
    run_dir = state["run_dir"]
    clip_paths = state["clip_paths"]
    clip_index_map = state["clip_index_map"]
    segment_durations = state["segment_durations"]
    clip_durations = state["clip_durations"]
    videos = state["videos"]

    TRANSITION_DURATION = 1.0

    # Clip extension / slowdown 
    # Also walk through clip_index_map to get final clip order
    ordered_paths = []
    ordered_durations = []

    if clip_index_map:
        valid_seg_positions = []
        for seg_pos, clip_idx in enumerate(clip_index_map):
            if clip_idx in clip_paths:
                valid_seg_positions.append((seg_pos, clip_idx))
        for i, (seg_pos, clip_idx) in enumerate(valid_seg_positions):
            src = clip_paths[clip_idx]
            is_last = (i == len(valid_seg_positions) - 1)
            if segment_durations and seg_pos < len(segment_durations):
                target_dur = segment_durations[seg_pos]
                # Add overlap time to all but the last clip so the crossfade
                # doesn't reduce the segment's actual visible duration.
                if is_last:
                    adjusted_dur = target_dur
                else:
                    adjusted_dur = target_dur + TRANSITION_DURATION
                slowed_name = f"clip_{clip_idx}_seg{seg_pos}_slowed.mp4"
                slowed_path = os.path.join(run_dir, slowed_name)
                if clip_durations and clip_idx < len(clip_durations):
                    clip_dur = clip_durations[clip_idx]
                else:
                    clip_dur = target_dur
                try:
                    _slowdown_clip_to_duration(src, adjusted_dur, clip_dur, slowed_path)
                    ordered_paths.append(slowed_path)
                    ordered_durations.append(adjusted_dur)
                except Exception:
                    ordered_paths.append(src)
                    ordered_durations.append(target_dur)
            else:
                ordered_paths.append(src)
                ordered_durations.append(None)
    else:
        # If no clip_index_map just use index order
        ordered_paths = []
        for i in sorted(clip_paths):
            ordered_paths.append(clip_paths[i])
        ordered_durations = [None] * len(ordered_paths)

    # Optional optical flow normalization
    if use_optical_flow and len(ordered_paths) > 1:
        import cv2
        import numpy as np

        # Returns the mean optical flow magnitude across sampled frame pairs
        def compute_motion_score(video_path, sample_every=3):
            cap = cv2.VideoCapture(video_path)
            magnitudes = []
            prev_gray = None
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % sample_every == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        flow = cv2.calcOpticalFlowFarneback(
                            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                        mag, temp = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                        magnitudes.append(float(np.mean(mag)))
                    prev_gray = gray
                frame_idx += 1
            cap.release()
            if magnitudes:
                return float(np.mean(magnitudes))
            else:
                return 0.0

        # Remaps a clip's frame timing to adjust its perceived motion energy
        # speed_factor < 1.0 = skip frames (faster and more energy)
        # speed_factor > 1.0 = blend adjacent frames (slower and less energy)
        def remap_clip_motion(input_path, output_path, speed_factor, fps=10):
            cap = cv2.VideoCapture(input_path)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
            if not frames:
                shutil.copy2(input_path, output_path)
                return
            n = len(frames)
            output_frames = []
            if speed_factor >= 1.0:
                # Skip frames
                for i in range(n):
                    src_idx = min(int(i * speed_factor), n - 1)
                    output_frames.append(frames[src_idx])
            else:
                # Blend frames
                for i in range(n):
                    src_f = i * speed_factor
                    lo = int(src_f)
                    hi = min(lo + 1, n - 1)
                    alpha = src_f - lo
                    blended = cv2.addWeighted(frames[lo], 1 - alpha,
                                              frames[hi], alpha, 0)
                    output_frames.append(blended)
            h, w = output_frames[0].shape[:2]
            writer = cv2.VideoWriter(
                output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in output_frames:
                writer.write(f)
            writer.release()

        scores = {}
        for p in ordered_paths:
            scores[p] = compute_motion_score(p)
        valid_scores = []
        for s in scores.values():
            if s > 0:
                valid_scores.append(s)
        if valid_scores:
            target_score = float(np.mean(valid_scores)) # Mean optical flow value
            of_dir = os.path.join(run_dir, "optical_flow")
            os.makedirs(of_dir, exist_ok=True)
            normalized_paths = []
            for path in ordered_paths:
                score = scores[path]
                out_path = os.path.join(of_dir, os.path.basename(path))
                if target_score > 0 and score > 0:
                    speed_factor = target_score / score
                    if abs(speed_factor - 1.0) > 0.15: # Give some deviation room so not every clips is adjusted
                        remap_clip_motion(path, out_path, speed_factor)
                    else:
                        shutil.copy2(path, out_path)
                else:
                    shutil.copy2(path, out_path)
                normalized_paths.append(out_path)
            ordered_paths = normalized_paths

    # Concatenation 
    combined_filename = None
    if len(ordered_paths) > 1:
        try:
            combined_path = os.path.join(run_dir, "combined.mp4")
            _concatenate_clips(ordered_paths, combined_path,
                               ordered_durations, TRANSITION_DURATION)
            combined_filename = f"{run_folder_name}/combined.mp4"
        except Exception as e:
            return jsonify({"error": f"Concatenation failed: {str(e)}"}), 500
    elif len(ordered_paths) == 1:
        if videos:
            combined_filename = videos[0]["filename"]
        else:
            combined_filename = None

    # Persist so combine_audio can find it
    with _pending_combine_lock:
        _pending_combine["combined_filename"] = combined_filename

    return jsonify({"combined_filename": combined_filename, "videos": videos})

# Fourth Tab
# Final step used when user clicks combine audio with video
#
# Uses FFmpeg stream copy mode to just merge the files together
@app.route("/combine_audio", methods=["POST"])
def combine_audio():
    import subprocess
    import imageio_ffmpeg

    audio_file = request.files.get("audio")
    combined_filename = request.form.get("combined_filename")

    if not audio_file:
        return jsonify({"error": "No audio file provided"}), 400
    if not combined_filename:
        return jsonify({"error": "No combined_filename provided"}), 400

    video_path = os.path.join("static", "videos", combined_filename)
    if not os.path.isfile(video_path):
        return jsonify({"error": f"Video not found: {combined_filename}"}), 404

    # Save uploaded audio to a temp file so ffmpeg can read it from disk
    # The extension is preserved so ffmpeg can detect the format correctly
    audio_ext = os.path.splitext(audio_file.filename)[1] or ".audio"
    with tempfile.NamedTemporaryFile(suffix=audio_ext, delete=False) as tmp:
        audio_path = tmp.name
        audio_file.save(audio_path)

    run_dir = os.path.dirname(video_path)
    out_path = os.path.join(run_dir, "combined_with_audio.mp4")
    run_folder = os.path.basename(run_dir)
    out_filename = f"{run_folder}/combined_with_audio.mp4"

    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-i", video_path,
                "-i", audio_path,
                "-c", "copy",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-shortest",
                out_path,
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        return jsonify({"error": e.stderr.decode(errors="replace")}), 500
    finally:
        # Clean up temp audio file
        os.unlink(audio_path)

    return jsonify({"filename": out_filename})

if __name__ == "__main__":
    print("AI Music Video Generator API running at http://localhost:5000")
    app.run(port=5000, debug=False, threaded=True)