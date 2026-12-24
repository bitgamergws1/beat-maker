import io, os, subprocess, tempfile
import imageio_ffmpeg
import librosa
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
ALLOWED = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

def ffmpeg(*args):
    subprocess.run([FFMPEG, "-nostdin", "-loglevel", "error", "-y", *args], check=True, timeout=170)

def warm_up():
    # librosa compiles on first use; do it at boot, not during the first upload
    y = np.zeros(22050 * 5, dtype=np.float32)
    y[::11025] = 1
    librosa.beat.beat_track(y=y, sr=22050, trim=False)

# Must not run in a thread: Render starts gunicorn with --preload, and a worker forked
# while another thread is still compiling hangs on its first request.
warm_up()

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
        return jsonify(error="Sirf MP3, WAV, OGG, FLAC, M4A ya AAC."), 400
    with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
        f.save(tmp.name)
        try:
            with tempfile.TemporaryDirectory() as d:
                wav = os.path.join(d, "a.wav")
                ffmpeg("-i", tmp.name, "-t", "300", "-vn", "-ac", "1", "-ar", "22050", wav)
                y, sr = librosa.load(wav, sr=None)
            env = librosa.onset.onset_strength(y=y, sr=sr)
            # tempo from the middle 2 minutes: over a whole 5 min song this step runs short of memory
            mid, half = len(env) // 2, 2600
            bpm = librosa.feature.tempo(onset_envelope=env[max(0, mid - half):mid + half], sr=sr)[0]
            tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, bpm=float(bpm), trim=False)
            times = librosa.frames_to_time(frames, sr=sr)
            rms = librosa.feature.rms(y=y)[0]
            loud = [float(rms[i:i+10].max()) for i in frames]
        except Exception:
            app.logger.exception("audio failed")
            return jsonify(error="Ye file padhi nahi gayi. Dusri try karo."), 400
    bpm = float(np.atleast_1d(tempo)[0])
    return jsonify(bpm=round(bpm, 1), beats=[round(float(t), 3) for t in times],
                   hints=make_hints(loud), seconds=round(len(y) / sr, 3),
                   peaks=[round(float(np.abs(c).max()), 3) for c in np.array_split(y, min(4000, len(y))) if len(c)])

@app.post("/clean")
def clean():
    f = request.files.get("audio")
    if not f or not f.filename:
        return jsonify(error="Pehle file chuno."), 400
    filters = []
    if request.form.get("noise"):
        filters.append("afftdn=nr=12:nf=-30")
    if request.form.get("silence"):
        filters.append("silenceremove=start_periods=1:start_threshold=-35dB:"
                       "stop_periods=-1:stop_duration=0.4:stop_threshold=-35dB")
    if request.form.get("loud"):
        filters.append("loudnorm=I=-14:TP=-1.5:LRA=11")
    if not filters:
        return jsonify(error="Kam se kam ek option chuno."), 400
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in"), os.path.join(d, "out.mp3")
        f.save(src)
        try:
            ffmpeg("-i", src, "-vn", "-af", ",".join(filters), "-ar", "44100", "-b:a", "192k", out)
            with open(out, "rb") as result:
                data = result.read()
        except Exception:
            app.logger.exception("clean failed")
            return jsonify(error="Ye file process nahi hui. Chhoti ya dusri file try karo."), 400
    return send_file(io.BytesIO(data), mimetype="audio/mpeg", download_name="clean.mp3")

@app.errorhandler(413)
def too_big(_):
    return jsonify(error="File 15 MB se chhoti rakho."), 413

if __name__ == "__main__":
    app.run(debug=True)
