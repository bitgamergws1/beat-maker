import os, tempfile
import librosa
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
ALLOWED = {".mp3", ".wav", ".ogg", ".flac"}

def make_hints(loud):
    if not loud:
        return []
    low, high = np.percentile(loud, [25, 75])
    out = []
    for i, v in enumerate(loud):
        before = np.mean(loud[max(0, i - 4):i]) if i else v
        if v > before * 1.5 and v >= high:
            out.append("drop")
        elif v > high:
            out.append("strong")
        elif v < low:
            out.append("soft")
        else:
            out.append("normal")
    return out

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/beats")
def beats():
    f = request.files.get("song")
    if not f or not f.filename:
        return jsonify(error="Gaana select karo."), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED:
        return jsonify(error="Sirf MP3, WAV, OGG ya FLAC."), 400
    with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
        f.save(tmp.name)
        try:
            y, sr = librosa.load(tmp.name, sr=22050, mono=True, duration=300)
            env = librosa.onset.onset_strength(y=y, sr=sr)
            tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, trim=False)
            times = librosa.frames_to_time(frames, sr=sr)
            rms = librosa.feature.rms(y=y)[0]
            loud = [float(rms[i:i+10].max()) for i in frames]
        except Exception:
            app.logger.exception("audio failed")
            return jsonify(error="Ye file padhi nahi gayi. Dusri try karo."), 400
    bpm = float(np.atleast_1d(tempo)[0])
    return jsonify(bpm=round(bpm, 1), beats=[round(float(t), 3) for t in times],
                   hints=make_hints(loud))

@app.errorhandler(413)
def too_big(_):
    return jsonify(error="File 15 MB se chhoti rakho."), 413

if __name__ == "__main__":
    app.run(debug=True)
