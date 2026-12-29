import json
import os
import shutil
import subprocess
import tempfile
import wave
import sqlite3
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from faster_whisper import WhisperModel
from piper import PiperVoice
import argostranslate.translate


app = FastAPI(title="DubVerse Lite API")

# Allow the React frontend to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1):(5173|5174|4173|3000)$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store uploaded videos and extracted audio.
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
AUDIO_DIR = BASE_DIR / "audio"
VOICE_PATH = BASE_DIR / "voices" / "ur_PK-fasih-medium-model.onnx"

DATABASE_PATH = BASE_DIR / "dubverse.db"


def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db():
    connection = get_db_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                saved_filename TEXT NOT NULL UNIQUE,
                source_language TEXT NOT NULL DEFAULT 'en',
                target_language TEXT NOT NULL DEFAULT 'ur',
                status TEXT NOT NULL DEFAULT 'uploaded',
                output_filename TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS processing_jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects (id)
            )
        """)

        connection.commit()
    finally:
        connection.close()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


init_db()


if not VOICE_PATH.is_file():
    raise FileNotFoundError(
        f"Urdu voice model not found: {VOICE_PATH}"
    )

piper_voice = PiperVoice.load(VOICE_PATH)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}


@app.get("/")
def home():
    return {"message": "DubVerse Lite API is running!"}



@app.post("/upload")
async def upload_video(video: UploadFile = File(...)):
    original_filename = video.filename or "uploaded_video"
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        await video.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    saved_name = f"{uuid4().hex}{extension}"
    project_id = uuid4().hex
    destination = UPLOAD_DIR / saved_name
    size = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await video.read(1024 * 1024)

                if not chunk:
                    break

                size += len(chunk)

                if size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 100 MB upload limit."
                    )

                output.write(chunk)

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    finally:
        await video.close()

    timestamp = utc_now()

    try:
        connection = get_db_connection()
        try:
            connection.execute(
                """
                INSERT INTO projects (
                    id,
                    original_filename,
                    saved_filename,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    original_filename,
                    saved_name,
                    timestamp,
                    timestamp
                )
            )
            connection.commit()
        finally:
            connection.close()

    except Exception as error:
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Database error: {str(error)}"
        )

    return {
        "message": "Video uploaded and project saved successfully!",
        "project_id": project_id,
        "original_filename": original_filename,
        "saved_filename": saved_name,
        "size_bytes": size
    }


@app.get("/projects")
def get_projects():
    connection = get_db_connection()

    try:
        rows = connection.execute(
            "SELECT * FROM projects ORDER BY created_at DESC"
        ).fetchall()

        return {
            "total_projects": len(rows),
            "projects": [dict(row) for row in rows]
        }

    finally:
        connection.close()


@app.post("/extract-audio/{saved_filename}")
def extract_audio(saved_filename: str):
    if Path(saved_filename).name != saved_filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    extension = Path(saved_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    video_path = UPLOAD_DIR / saved_filename

    if not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded video not found. Upload the video first."
        )

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise HTTPException(
            status_code=500,
            detail="FFmpeg was not found. Check your installation."
        )

    audio_filename = f"{video_path.stem}.wav"
    audio_path = AUDIO_DIR / audio_filename

    command = [
        ffmpeg_path,
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_path)
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            check=False
        )
    except subprocess.TimeoutExpired:
        audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=504,
            detail="Audio extraction timed out."
        )

    if result.returncode != 0 or not audio_path.is_file():
        audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Audio extraction failed. Check the video format."
        )

    return {
        "message": "Audio extracted successfully!",
        "video_filename": saved_filename,
        "audio_filename": audio_filename,
        "audio_path": str(audio_path),
        "sample_rate": 16000,
        "channels": 1
    }


@lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )


@app.post("/transcribe/{audio_filename}")
def transcribe_audio(audio_filename: str):
    if Path(audio_filename).name != audio_filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid audio filename."
        )

    if Path(audio_filename).suffix.lower() != ".wav":
        raise HTTPException(
            status_code=400,
            detail="Only WAV audio files are supported."
        )

    audio_path = AUDIO_DIR / audio_filename

    if not audio_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Audio file not found. Extract audio first."
        )

    try:
        segments, info = get_whisper_model().transcribe(
            str(audio_path),
            beam_size=1
        )

        # Collect recognized speech and timestamps.
        transcript_segments = []

        for segment in segments:
            transcript_segments.append({
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip()
            })

        full_text = " ".join(
            segment["text"] for segment in transcript_segments
        )

        return {
            "message": "Speech-to-text completed successfully!",
            "audio_filename": audio_filename,
            "detected_language": info.language,
            "language_probability": round(
                info.language_probability, 3
            ),
            "transcript": full_text,
            "segments": transcript_segments
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(error)}"
        )


# Translation request models.
class TranslationSegment(BaseModel):
    start: float
    end: float
    text: str


class TranslationRequest(BaseModel):
    target_language: str = Field(min_length=2, max_length=5)
    segments: list[TranslationSegment] = Field(
        min_length=1,
        max_length=300
    )


SUPPORTED_LANGUAGES = {
    "ur", "ar", "es", "fr", "de", "hi", "it",
    "pt", "tr", "zh-CN", "ja", "ko", "ru", "en"
}

@app.post("/translate")
def translate_segments(request: TranslationRequest):
    target = request.target_language

    if target not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {target}"
        )

    translated_segments = []

    try:
        for segment in request.segments:
            translated_text = argostranslate.translate.translate(
                segment.text,
                "en",
                target
            )

            translated_segments.append({
                "start": segment.start,
                "end": segment.end,
                "original_text": segment.text,
                "translated_text": translated_text
            })

        return {
            "message": "Offline translation completed successfully!",
            "target_language": target,
            "segments": translated_segments
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Offline translation failed: {str(e)}"
        )

    try:
        # Send the transcript segments through batch translation.
        texts = [segment.text for segment in request.segments]
        translated_texts = translator.translate_batch(texts)

        translated_segments = []

        for segment, translated_text in zip(
            request.segments, translated_texts
        ):
            translated_segments.append({
                "start": segment.start,
                "end": segment.end,
                "original_text": segment.text,
                "translated_text": translated_text
            })

        return {
            "message": "Translation completed successfully!",
            "target_language": target,
            "segments": translated_segments
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Translation service failed: {str(exc)}"
        )

# Urdu text-to-speech request model.
class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.post("/synthesize")
def synthesize_urdu(request: SynthesizeRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    output_filename = f"{uuid4().hex}.wav"
    output_path = AUDIO_DIR / output_filename

    try:
        with wave.open(str(output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(piper_voice.config.sample_rate)

            for chunk in piper_voice.synthesize(text):
                wav.writeframes(chunk.audio_int16_bytes)

        if output_path.stat().st_size <= 44:
            output_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail="Speech generation produced no audio."
            )

        return FileResponse(
            path=output_path,
            media_type="audio/wav",
            filename=output_filename
        )

    except HTTPException:
        raise

    except Exception as error:
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Speech generation failed: {str(error)}"
        )

@app.post("/dub-video/{saved_filename}/{audio_filename}")
def dub_video(saved_filename: str, audio_filename: str):
    # Validate filenames to prevent directory traversal.
    if Path(saved_filename).name != saved_filename:
        raise HTTPException(status_code=400, detail="Invalid video filename.")

    if Path(audio_filename).name != audio_filename:
        raise HTTPException(status_code=400, detail="Invalid audio filename.")

    video_path = UPLOAD_DIR / saved_filename
    audio_path = AUDIO_DIR / audio_filename

    if video_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    if audio_path.suffix.lower() != ".wav":
        raise HTTPException(status_code=400, detail="Audio must be a WAV file.")

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Uploaded video not found.")

    if not audio_path.is_file():
        raise HTTPException(status_code=404, detail="Generated audio not found.")

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise HTTPException(status_code=500, detail="FFmpeg was not found.")

    output_filename = f"dubbed_{uuid4().hex}.mp4"
    output_path = UPLOAD_DIR / output_filename

    command = [
        ffmpeg_path,
        "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_path)
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            check=False
        )
    except subprocess.TimeoutExpired:
        output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=504, detail="Video dubbing timed out.")

    if result.returncode != 0 or not output_path.is_file():
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Video dubbing failed. Check that FFmpeg supports the input format."
        )

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=output_filename
    )

class DubWorkflowRequest(BaseModel):
    target_language: str = "ur"


@app.post("/dub-workflow/{saved_filename}")
def dub_workflow(saved_filename: str, request: DubWorkflowRequest):
    import numpy as np
    import soundfile as sf

    # 1. Validate the uploaded video.
    if Path(saved_filename).name != saved_filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    video_path = UPLOAD_DIR / saved_filename

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found.")

    if video_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    # This first workflow supports English-to-Urdu only.
    if request.target_language != "ur":
        raise HTTPException(
            status_code=400,
            detail="Currently, the automatic workflow supports English-to-Urdu only."
        )

    # 2. Extract the original audio.
    source_audio_path = AUDIO_DIR / f"{uuid4().hex}.wav"
    ffmpeg_path = shutil.which("ffmpeg")

    if not ffmpeg_path:
        raise HTTPException(status_code=500, detail="FFmpeg was not found.")

    extract_command = [
        ffmpeg_path, "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(source_audio_path)
    ]

    try:
        subprocess.run(
            extract_command,
            capture_output=True,
            text=True,
            check=True,
            timeout=180
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Audio extraction timed out.")
    except subprocess.CalledProcessError as error:
        source_audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Audio extraction failed: {error.stderr[-1500:]}"
        )

    # 3. Transcribe the English audio.
    try:
        segments, info = get_whisper_model().transcribe(
            str(source_audio_path),
            beam_size=1
        )

        transcript_segments = [
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip()
            }
            for segment in segments
            if segment.text.strip()
        ]

        if not transcript_segments:
            raise HTTPException(
                status_code=400,
                detail="No speech was detected in the video."
            )

        if info.language != "en":
            raise HTTPException(
                status_code=400,
                detail=f"This workflow expects English speech. Detected: {info.language}"
            )

    except HTTPException:
        source_audio_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        source_audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(error)}"
        )

    # 4. Translate each segment into Urdu and synthesize its voice.
    sample_rate = piper_voice.config.sample_rate
    audio_clips = []

    try:
        for segment in transcript_segments:
            translated_text = argostranslate.translate.translate(
                segment["text"],
                "en",
                "ur"
            )

            if not translated_text.strip():
                continue

            chunks = list(piper_voice.synthesize(translated_text))
            if not chunks:
                continue

            pcm_bytes = b"".join(
                chunk.audio_int16_bytes for chunk in chunks
            )

            clip = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
            clip /= 32768.0

            audio_clips.append({
                "start": segment["start"],
                "audio": clip
            })

    except Exception as error:
        source_audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Translation or voice generation failed: {str(error)}"
        )

    if not audio_clips:
        source_audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="No Urdu voice segments could be generated."
        )

    # 5. Build one Urdu audio timeline using the original timestamps.
    try:
        with wave.open(str(source_audio_path), "rb") as source_wav:
            original_duration = (
                source_wav.getnframes() / source_wav.getframerate()
            )

        total_samples = int(np.ceil(original_duration * sample_rate))
        timeline = np.zeros(total_samples, dtype=np.float32)

        for item in audio_clips:
            start_sample = int(round(item["start"] * sample_rate))

            if start_sample >= total_samples:
                continue

            available_samples = total_samples - start_sample
            clip = item["audio"][:available_samples]
            end_sample = start_sample + len(clip)

            timeline[start_sample:end_sample] += clip

        # Prevent clipping when translated segments overlap.
        peak = float(np.max(np.abs(timeline)))
        if peak > 0.98:
            timeline *= 0.98 / peak

        dubbed_audio_path = AUDIO_DIR / f"{uuid4().hex}.wav"
        sf.write(
            str(dubbed_audio_path),
            timeline,
            sample_rate,
            subtype="PCM_16"
        )

    except Exception as error:
        source_audio_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Audio timeline creation failed: {str(error)}"
        )

    # 6. Combine the complete video with the Urdu audio.
    output_filename = f"dubbed_{uuid4().hex}.mp4"
    output_path = UPLOAD_DIR / output_filename

    command = [
        ffmpeg_path, "-y",
        "-i", str(video_path),
        "-i", str(dubbed_audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-t", f"{original_duration:.3f}",
        "-movflags", "+faststart",
        str(output_path)
    ]

    try:
        subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=300
        )

        return FileResponse(
            path=output_path,
            media_type="video/mp4",
            filename=output_filename
        )

    except subprocess.TimeoutExpired:
        output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=504, detail="Video export timed out.")
    except subprocess.CalledProcessError as error:
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Video export failed: {error.stderr[-1500:]}"
        )
    finally:
        source_audio_path.unlink(missing_ok=True)
        dubbed_audio_path.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8001")))
