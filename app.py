import os
import re
import uuid
import base64
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import torch
import torchaudio
from flask import Flask, request, jsonify
from flask_cors import CORS
from demucs.pretrained import get_model
from demucs.apply import apply_model

# Maximize CPU thread utilization for systems without CUDA
torch.set_num_threads(os.cpu_count() or 4)

app = Flask(__name__)
CORS(
    app,
    resources={r"/api/*": {"origins": "*"}},
    allow_headers=["Content-Type", "X-Pinggy-No-Screen", "ngrok-skip-browser-warning"]
)

# Load htdemucs_6s once at startup
device = "cpu"
model = get_model("htdemucs_6s")
model.to(device)
model.eval()

YT_REGEX = re.compile(
    r'^(https?://)?(www\.)?(youtube\.com/(watch\?v=|shorts/|embed/)|youtu\.be/)[\w-]+'
)

def download_youtube_audio(yt_url: str, output_base: str) -> tuple[str, str]:
    """Downloads best audio and fetches title in a single yt-dlp pass."""
    out_template = f"{output_base}.%(ext)s"
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--extractor-args", "youtube:player_client=android,web",
        "--js-runtimes", "node",
        "--remote-components", "ejs:github",
        "-f", "bestaudio/best",
        "--print", "after_move:title",
        "--print", "after_move:filepath",
        "-o", out_template,
        yt_url
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {res.stderr.strip()}")

    lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
    if len(lines) < 2 or not os.path.exists(lines[-1]):
        raise FileNotFoundError("Downloaded audio file not found.")
    return lines[-1], lines[-2]


def encode_stem_mp3(args: tuple[str, torch.Tensor, int, str]) -> tuple[str, str]:
    """Encodes a single stem tensor to 320kbps MP3 via ffmpeg."""
    source_name, stem_tensor, sr, output_dir = args
    temp_wav = os.path.join(output_dir, f"{source_name}.wav")
    temp_mp3 = os.path.join(output_dir, f"{source_name}.mp3")

    try:
        sf.write(temp_wav, stem_tensor.cpu().numpy().T, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_wav, "-b:a", "320k", temp_mp3],
            capture_output=True,
            check=True
        )
        with open(temp_mp3, "rb") as f:
            b64_audio = base64.b64encode(f.read()).decode("utf-8")
        return source_name, f"data:audio/mp3;base64,{b64_audio}"
    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        if os.path.exists(temp_mp3):
            os.remove(temp_mp3)


@app.route("/api/separate", methods=["POST"])
def separate_stems():
    data = request.get_json(silent=True) or {}
    yt_url = (data.get("yt_url") or "").strip()

    if not yt_url or not YT_REGEX.match(yt_url):
        return jsonify({"error": "Please enter a valid YouTube link."}), 400

    job_id = str(uuid.uuid4())
    base_dir = "/tmp" if os.name != "nt" else "."
    base_input = os.path.join(base_dir, f"{job_id}_input")
    output_dir = os.path.join(base_dir, f"{job_id}_stems")
    os.makedirs(output_dir, exist_ok=True)
    local_audio = None
    decoded_wav = None

    try:
        # 1. Single-pass YouTube download + title extraction
        local_audio, track_title = download_youtube_audio(yt_url, base_input)

        # 2. Fast decode to WAV if yt-dlp downloaded WebM/Opus/M4A
        if not local_audio.lower().endswith(".wav"):
            decoded_wav = f"{base_input}_decoded.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", local_audio, "-ar", str(model.samplerate), "-ac", "2", decoded_wav],
                capture_output=True,
                check=True
            )
            read_path = decoded_wav
        else:
            read_path = local_audio

        audio_np, sr = sf.read(read_path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(audio_np.T)

        if sr != model.samplerate:
            wav = torchaudio.transforms.Resample(sr, model.samplerate)(wav)
            sr = model.samplerate

        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2, :]

        ref = wav.mean(0)
        wav = (wav - ref.mean()) / (ref.std() + 1e-8)

        # 3. Run Demucs 6-stem separation (shifts=3 for clean isolation, overlap=0.1 for faster CPU chunks)
        with torch.no_grad():
            sources = apply_model(
                model, wav.unsqueeze(0).to(device), shifts=3, split=True, overlap=0.1
            )[0]

        sources = sources * (ref.std() + 1e-8) + ref.mean()

        # 4. Encode all 5 stems to 320kbps MP3 simultaneously
        target_stems = ["drums", "guitar", "piano", "vocals", "bass"]
        tasks = [
            (source_name, sources[idx], sr, output_dir)
            for idx, source_name in enumerate(model.sources)
            if source_name in target_stems
        ]
        with ThreadPoolExecutor(max_workers=5) as executor:
            stems_data = dict(executor.map(encode_stem_mp3, tasks))

        return jsonify({
            "job_id": job_id,
            "title": track_title,
            "stems": stems_data
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        for fpath in (local_audio, decoded_wav):
            if fpath and os.path.exists(fpath):
                os.remove(fpath)
        if os.path.exists(output_dir) and not os.listdir(output_dir):
            os.rmdir(output_dir)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))