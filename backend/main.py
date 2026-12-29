import os
import shutil
import sqlite3
import subprocess
import wave
import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from dotenv import load_dotenv
from google import genai

import numpy as np
import soundfile as sf

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from faster_whisper import WhisperModel
from piper import PiperVoice
import requests
# Load environment variables from backend/.env
load_dotenv()

# Gemini AI configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Sync Labs AI lip-sync configuration
SYNC_API_KEY = os.getenv("SYNC_API_KEY")
SYNC_API_URL = "https://api.sync.so/v2"
SYNC_FREE_MAX_DURATION = 15
# Initialize Gemini only when an API key is available
gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)


app = FastAPI(title="DubVerse Lite API")


# Allow the React frontend to communicate with FastAPI.
cors_origins = [
    "https://dub-verse-lite.vercel.app",
]

# Also allow additional origins configured in the environment.
extra_origins = os.getenv("CORS_ALLOWED_ORIGINS", "")
cors_origins.extend(
    origin.strip()
    for origin in extra_origins.split(",")
    if origin.strip()
)

# Remove duplicate origins.
cors_origins = list(set(cors_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
AUDIO_DIR = BASE_DIR / "audio"
DATABASE_PATH = BASE_DIR / "dubverse.db"

UPLOAD_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)

# NOTE: These were used in your code but not defined in the pasted file.
# If you already define them elsewhere in your real main.py, keep ONE copy only.
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB

# NOTE: piper_voice was also used but not defined in the pasted file.
# Point PIPER_MODEL_PATH at your Urdu .onnx voice (the .onnx.json must sit beside it).
PIPER_MODEL_PATH = os.getenv(
    "PIPER_MODEL_PATH",
    str(BASE_DIR / "Voices" / "ur_PK-fasih-medium-model.onnx")
)


@lru_cache(maxsize=1)
def get_piper_voice() -> PiperVoice:
    return PiperVoice.load(PIPER_MODEL_PATH)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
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

        # Problem 6: store transcript + translated segments.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS transcript_segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                segment_order INTEGER NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                original_text TEXT NOT NULL,
                translated_text TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (project_id)
                    REFERENCES projects(id)
                    ON DELETE CASCADE,
                UNIQUE (project_id, segment_order),
                CHECK (start_time >= 0),
                CHECK (end_time >= start_time)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_transcript_segments_project_id
            ON transcript_segments(project_id)
        """)

        connection.commit()
    finally:
        connection.close()


init_db()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def update_project_status(
    saved_filename: str,
    status: str,
    output_filename: str = None,
    error_message: str = None,
):
    """Updates status AND deliberately overwrites output_filename/error_message.

    Use this for 'completed' (sets output, clears error) and 'failed'
    (sets error). For a status-only change use set_project_status().
    """
    connection = get_db_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE projects
            SET status = ?,
                output_filename = ?,
                error_message = ?,
                updated_at = ?
            WHERE saved_filename = ?
            """,
            (status, output_filename, error_message, utc_now(), saved_filename),
        )

        if cursor.rowcount == 0:
            raise ValueError(f"Project not found: {saved_filename}")

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def set_project_status(saved_filename: str, status: str):
    """Problem 2 fix: changes ONLY status and updated_at."""
    connection = get_db_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE projects
            SET status = ?, updated_at = ?
            WHERE saved_filename = ?
            """,
            (status, utc_now(), saved_filename),
        )

        if cursor.rowcount == 0:
            raise ValueError(f"Project not found: {saved_filename}")

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def mark_project_failed(saved_filename: str, message: str):
    """Record a failure without ever hiding the original error."""
    try:
        update_project_status(
            saved_filename,
            "failed",
            output_filename=None,
            error_message=message[:2000],
        )
    except Exception:
        pass


def save_transcript_segments(saved_filename: str, segments: list[dict]):
    """Replace the stored segments of a project with the given ones."""
    connection = get_db_connection()
    try:
        row = connection.execute(
            "SELECT id FROM projects WHERE saved_filename = ?",
            (saved_filename,),
        ).fetchone()

        if row is None:
            raise ValueError(f"Project not found: {saved_filename}")

        project_id = row["id"]
        timestamp = utc_now()

        # Re-running the workflow replaces the old transcript.
        connection.execute(
            "DELETE FROM transcript_segments WHERE project_id = ?",
            (project_id,),
        )

        connection.executemany(
            """
            INSERT INTO transcript_segments (
                project_id, segment_order, start_time, end_time,
                original_text, translated_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    project_id,
                    index,
                    item["start"],
                    max(item["end"], item["start"]),
                    item["original_text"],
                    item["translated_text"],
                    timestamp,
                )
                for index, item in enumerate(segments)
            ],
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Basic routes
# ---------------------------------------------------------------------------
@app.get("/")
def home():
    return {"message": "DubVerse Lite API is running!"}


@app.post("/upload")
async def upload_video(video: UploadFile = File(...)):
    extension = Path(video.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        await video.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    saved_name = f"{uuid4().hex}{extension}"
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

    project_id = uuid4().hex
    timestamp = utc_now()

    connection = get_db_connection()
    try:
        connection.execute(
            """
            INSERT INTO projects (
                id, original_filename, saved_filename,
                source_language, target_language, status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                video.filename or saved_name,
                saved_name,
                "en",
                "ur",
                "uploaded",
                timestamp,
                timestamp,
            ),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        destination.unlink(missing_ok=True)
        raise
    finally:
        connection.close()

    return {
        "message": "Video saved successfully!",
        "project_id": project_id,
        "original_filename": video.filename,
        "saved_filename": saved_name,
        "size_bytes": size,
    }


@app.post("/extract-audio/{saved_filename}")
def extract_audio(saved_filename: str):
    if Path(saved_filename).name != saved_filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    extension = Path(saved_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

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
        raise HTTPException(status_code=504, detail="Audio extraction timed out.")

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
    return WhisperModel("base", device="cpu", compute_type="int8")


@app.post("/transcribe/{audio_filename}")
def transcribe_audio(audio_filename: str):
    if Path(audio_filename).name != audio_filename:
        raise HTTPException(status_code=400, detail="Invalid audio filename.")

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

        full_text = " ".join(segment["text"] for segment in transcript_segments)

        return {
            "message": "Speech-to-text completed successfully!",
            "audio_filename": audio_filename,
            "detected_language": info.language,
            "language_probability": round(info.language_probability, 3),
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
    segments: list[TranslationSegment] = Field(min_length=1, max_length=300)


def translate_segments_with_gemini(segments, target_language="ur"):
    """
    Translate dialogue together so Gemini can use context
    while preserving the original segment order and timing.
    """

    if gemini_client is None:
        raise RuntimeError(
            "Gemini API key is missing. Check backend/.env."
        )

    if target_language != "ur":
        raise ValueError(
            "Gemini translation is currently configured for Urdu only."
        )

    dialogue = [
        {
            "id": index,
            "text": segment.text if hasattr(segment, "text") else segment["text"]
        }
        for index, segment in enumerate(segments)
    ]

    prompt = f"""
You are a professional English-to-Pakistani-Urdu dialogue translator.

Translate the following dialogue into natural, conversational Pakistani Urdu.

IMPORTANT RULES:
1. Write Urdu using Urdu script (اردو رسم الخط), not Roman Urdu.
2. Preserve character names and proper nouns exactly.
3. Preserve the original meaning, emotion, and conversational tone.
4. Use the surrounding dialogue to understand context.
5. Do not add explanations or extra information.
6. Return exactly one translation for every input segment.
7. Keep the same IDs and original order.
8. Return valid JSON only, using this format:
[
  {{"id": 0, "translated_text": "اردو ترجمہ"}},
  {{"id": 1, "translated_text": "اردو ترجمہ"}}
]

Dialogue:
{json.dumps(dialogue, ensure_ascii=False)}
"""

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        response_text = response.text.strip()

        # Remove Markdown code fences if Gemini includes them.
        response_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response_text
        ).strip()

        translations = json.loads(response_text)

        if not isinstance(translations, list):
            raise ValueError("Gemini did not return a JSON list.")

        if len(translations) != len(segments):
            raise ValueError(
                "Gemini returned an incorrect number of translations."
            )

        translated_by_id = {}

        for item in translations:
            segment_id = item.get("id")
            translated_text = item.get("translated_text", "").strip()

            if not isinstance(segment_id, int):
                raise ValueError("Invalid segment ID returned by Gemini.")

            if not translated_text:
                raise ValueError("Gemini returned an empty translation.")

            # Require Urdu/Arabic-script characters in each translation.
            if not re.search(r"[\u0600-\u06FF]", translated_text):
                raise ValueError(
                    f"Segment {segment_id} is not written in Urdu script."
                )

            translated_by_id[segment_id] = translated_text

        if set(translated_by_id) != set(range(len(segments))):
            raise ValueError("Gemini returned missing or duplicate segment IDs.")

        return [
            translated_by_id[index]
            for index in range(len(segments))
        ]

    except Exception as e:
        raise RuntimeError(f"Gemini translation failed: {str(e)}")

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

    if target != "ur":
        raise HTTPException(
            status_code=400,
            detail="Gemini translation is currently available for Urdu only."
        )

    try:
        translations = translate_segments_with_gemini(
            request.segments,
            target_language=target
        )

        translated_segments = []

        for index, segment in enumerate(request.segments):
            translated_segments.append({
                "start": segment.start,
                "end": segment.end,
                "original_text": segment.text,
                "translated_text": translations[index]
            })

        return {
            "message": "Gemini translation completed successfully!",
            "target_language": target,
            "segments": translated_segments
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini translation failed: {str(e)}"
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
        voice = get_piper_voice()

        with wave.open(str(output_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(voice.config.sample_rate)

            for chunk in voice.synthesize(text):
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


# ---------------------------------------------------------------------------
# Automatic dubbing workflow (with status tracking)
# ---------------------------------------------------------------------------

def generate_lipsync_video(video_path: Path, audio_path: Path) -> Path:
    """Submit a video and its Urdu audio to Sync Labs and download the result."""

    if not SYNC_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Sync Labs API key is missing. Check backend/.env."
        )

    if not video_path.is_file() or not audio_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="The video or Urdu audio file was not found."
        )

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise HTTPException(status_code=500, detail="FFmpeg was not found.")

    # Check the video duration before using a Sync Labs generation.
    probe = subprocess.run(
        [
            ffmpeg_path, "-i", str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30
    )

    duration_match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
        probe.stderr
    )

    if not duration_match:
        raise HTTPException(
            status_code=400,
            detail="Could not determine the video duration."
        )

    hours, minutes, seconds = duration_match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    if duration > SYNC_FREE_MAX_DURATION:
        raise HTTPException(
            status_code=400,
            detail="The current Sync Labs free limit is 15 seconds per generation."
        )

    headers = {
        "x-api-key": SYNC_API_KEY,
        "Idempotency-Key": str(uuid4())
    }

    # Submit the original video and generated Urdu audio.
    try:
        with video_path.open("rb") as video_file, audio_path.open("rb") as audio_file:
            response = requests.post(
                f"{SYNC_API_URL}/generate",
                headers=headers,
                files={
                    "video": (video_path.name, video_file, "video/mp4"),
                    "audio": (audio_path.name, audio_file, "audio/wav")
                },
                data={"model": "sync-3"},
                timeout=180
            )

        response.raise_for_status()
        generation = response.json()

    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not submit the lip-sync request: {str(error)}"
        )

    generation_id = generation.get("id")

    if not generation_id:
        raise HTTPException(
            status_code=502,
            detail="Sync Labs did not return a generation ID."
        )

    # Check the generation status, allowing up to 10 minutes.
    result = None

    for _ in range(60):
        try:
            status_response = requests.get(
                f"{SYNC_API_URL}/generate/{generation_id}",
                headers={"x-api-key": SYNC_API_KEY},
                timeout=60
            )
            status_response.raise_for_status()
            result = status_response.json()

        except requests.RequestException as error:
            raise HTTPException(
                status_code=502,
                detail=f"Could not check lip-sync status: {str(error)}"
            )

        status = result.get("status")

        if status == "COMPLETED":
            break

        if status in {"FAILED", "REJECTED"}:
            raise HTTPException(
                status_code=502,
                detail=f"Sync Labs generation failed: {result.get('error')}"
            )

        import time
        time.sleep(10)

    else:
        raise HTTPException(
            status_code=504,
            detail="Lip-sync generation is taking too long. Check Sync Labs status."
        )

    output_url = result.get("outputUrl")

    if not output_url:
        raise HTTPException(
            status_code=502,
            detail="Sync Labs completed the generation but returned no output URL."
        )

    # Download the completed lip-synced video.
    output_path = UPLOAD_DIR / f"lipsynced_{uuid4().hex}.mp4"

    try:
        download = requests.get(
            output_url,
            stream=True,
            timeout=180
        )
        download.raise_for_status()

        with output_path.open("wb") as output_file:
            for chunk in download.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output_file.write(chunk)

    except requests.RequestException as error:
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=502,
            detail=f"Could not download the lip-synced video: {str(error)}"
        )

    return output_path

class DubWorkflowRequest(BaseModel):
    target_language: str = "ur"


def run_dub_workflow(saved_filename: str, video_path: Path):
    """Processes video, transcribes speech, translates it,
    generates Urdu audio and exports the dubbed video."""

    ffmpeg_path = shutil.which("ffmpeg")

    if not ffmpeg_path:
        raise HTTPException(
            status_code=500,
            detail="FFmpeg was not found."
        )

    source_audio_path = AUDIO_DIR / f"{uuid4().hex}.wav"
    dubbed_audio_path = AUDIO_DIR / f"{uuid4().hex}.wav"
    output_path = None

    try:
        # 1. Extract original audio.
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
            raise HTTPException(
                status_code=504,
                detail="Audio extraction timed out."
            )
        except subprocess.CalledProcessError as error:
            raise HTTPException(
                status_code=500,
                detail=f"Audio extraction failed: {error.stderr[-1500:]}"
            )

        # 2. Transcribe English audio.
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

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Transcription failed: {str(error)}"
            )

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

        # 3. Translate dialogue and prepare Urdu voice.
        try:
            translated_texts = translate_segments_with_gemini(
                transcript_segments,
                target_language="ur"
            )

            voice = get_piper_voice()
            sample_rate = voice.config.sample_rate

            audio_clips = []
            saved_segments = []

            # 4. Generate Urdu speech for every segment.
            for segment, translated_text in zip(
                transcript_segments,
                translated_texts
            ):
                saved_segments.append({
                    "start": segment["start"],
                    "end": segment["end"],
                    "original_text": segment["text"],
                    "translated_text": translated_text,
                })

                if not translated_text.strip():
                    continue

                chunks = list(voice.synthesize(translated_text))

                if not chunks:
                    continue

                pcm_bytes = b"".join(
                    chunk.audio_int16_bytes for chunk in chunks
                )

                clip = np.frombuffer(
                    pcm_bytes,
                    dtype=np.int16
                ).astype(np.float32)

                clip /= 32768.0

                audio_clips.append({
                    "start": segment["start"],
                    "end": segment["end"],
                    "audio": clip
                })

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Translation or voice generation failed: {str(error)}"
            )

        if not audio_clips:
            raise HTTPException(
                status_code=500,
                detail="No Urdu voice segments could be generated."
            )

        # 5. Save translated transcript.
        try:
            save_transcript_segments(
                saved_filename,
                saved_segments
            )
        except Exception as error:
            print(
                f"Warning: could not save transcript segments: {error}"
            )

        # 6. Build Urdu audio timeline using original timestamps.
        try:
            with wave.open(str(source_audio_path), "rb") as source_wav:
                original_duration = (
                    source_wav.getnframes() /
                    source_wav.getframerate()
                )

            total_samples = int(
                np.ceil(original_duration * sample_rate)
            )

            timeline = np.zeros(
                total_samples,
                dtype=np.float32
            )

            for item in audio_clips:
                start_sample = int(
                    round(item["start"] * sample_rate)
                )

                end_sample = int(
                    round(item["end"] * sample_rate)
                )

                if start_sample >= total_samples:
                    continue

                slot_samples = (
                    min(end_sample, total_samples) - start_sample
                )

                if slot_samples <= 0:
                    continue

                clip = item["audio"]

                slot_duration = slot_samples / sample_rate
                clip_duration = len(clip) / sample_rate

                # Speed up speech if it exceeds the original segment duration.
                if clip_duration > slot_duration:
                    tempo = clip_duration / slot_duration
                    filters = []

                    while tempo > 2.0:
                        filters.append("atempo=2.0")
                        tempo /= 2.0

                    filters.append(f"atempo={tempo:.6f}")

                    input_temp = (
                        AUDIO_DIR / f"temp_input_{uuid4().hex}.wav"
                    )

                    output_temp = (
                        AUDIO_DIR / f"temp_output_{uuid4().hex}.wav"
                    )

                    try:
                        sf.write(
                            str(input_temp),
                            clip,
                            sample_rate,
                            subtype="PCM_16"
                        )

                        command = [
                            ffmpeg_path,
                            "-y",
                            "-i", str(input_temp),
                            "-filter:a", ",".join(filters),
                            "-ar", str(sample_rate),
                            "-ac", "1",
                            str(output_temp)
                        ]

                        subprocess.run(
                            command,
                            check=True,
                            capture_output=True,
                            text=True
                        )

                        clip, _ = sf.read(
                            str(output_temp),
                            dtype="float32"
                        )

                    finally:
                        input_temp.unlink(missing_ok=True)
                        output_temp.unlink(missing_ok=True)

                # Keep audio inside its allocated segment.
                clip = clip[:slot_samples]

                end_sample = start_sample + len(clip)

                timeline[start_sample:end_sample] += clip

            # Prevent clipping when segments overlap.
            peak = float(np.max(np.abs(timeline)))

            if peak > 0.98:
                timeline *= 0.98 / peak

            sf.write(
                str(dubbed_audio_path),
                timeline,
                sample_rate,
                subtype="PCM_16"
            )

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Audio timeline creation failed: {str(error)}"
            )

        # 7. Combine original video and Urdu audio.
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
        except subprocess.TimeoutExpired:
            output_path.unlink(missing_ok=True)

            raise HTTPException(
                status_code=504,
                detail="Video export timed out."
            )
        except subprocess.CalledProcessError as error:
            output_path.unlink(missing_ok=True)

            raise HTTPException(
                status_code=500,
                detail=f"Video export failed: {error.stderr[-1500:]}"
            )

        # 8. Update project status.
        update_project_status(
            saved_filename,
            "completed",
            output_filename=output_filename,
            error_message=None,
        )

        return FileResponse(
            path=output_path,
            media_type="video/mp4",
            filename=output_filename
        )

    finally:
        source_audio_path.unlink(missing_ok=True)
        dubbed_audio_path.unlink(missing_ok=True)

@app.post("/dub-workflow/{saved_filename}")
def dub_workflow(saved_filename: str, request: DubWorkflowRequest):
    # 1. Validate the request BEFORE touching the project's status.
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

    # Mark the project as processing (status-only update, keeps other fields).
    try:
        set_project_status(saved_filename, "processing")
    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Project not found in the database. Upload the video first."
        )

    # Run the workflow; any failure is saved as 'failed' with its message.
    try:
        return run_dub_workflow(saved_filename, video_path)
    except HTTPException as error:
        mark_project_failed(saved_filename, str(error.detail))
        raise
    except Exception as error:
        mark_project_failed(saved_filename, f"Unexpected error: {error}")
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {str(error)}"
        )

@app.post("/projects/{project_id}/lipsync")
def apply_project_lipsync(project_id: str):
    # Find the project and its completed dubbed video.
    connection = get_db_connection()
    try:
        project = connection.execute(
            "SELECT * FROM projects WHERE id = ?",
            (project_id,)
        ).fetchone()
    finally:
        connection.close()

    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    if project["status"] != "completed" or not project["output_filename"]:
        raise HTTPException(
            status_code=400,
            detail="Generate the Urdu dub before applying lip-sync."
        )

    original_video = UPLOAD_DIR / project["saved_filename"]
    dubbed_video = UPLOAD_DIR / project["output_filename"]

    if not original_video.is_file() or not dubbed_video.is_file():
        raise HTTPException(
            status_code=404,
            detail="Original or dubbed video file was not found."
        )

    # Extract the Urdu audio from the completed dubbed video.
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise HTTPException(status_code=500, detail="FFmpeg was not found.")

    temp_audio = AUDIO_DIR / f"lipsync_audio_{uuid4().hex}.wav"

    try:
        command = [
            ffmpeg_path, "-y",
            "-i", str(dubbed_video),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(temp_audio)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            check=False
        )

        if result.returncode != 0 or not temp_audio.is_file():
            raise HTTPException(
                status_code=500,
                detail="Could not extract Urdu audio from the dubbed video."
            )

        # Apply lip-sync to the original video using the Urdu audio.
        lipsynced_video = generate_lipsync_video(
            original_video,
            temp_audio
        )

        return FileResponse(
            path=lipsynced_video,
            media_type="video/mp4",
            filename=lipsynced_video.name
        )

    finally:
        temp_audio.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Project routes
# ---------------------------------------------------------------------------
@app.get("/projects")
def list_projects():
    connection = get_db_connection()
    try:
        rows = connection.execute(
            "SELECT * FROM projects ORDER BY created_at DESC"
        ).fetchall()
        return {"projects": [dict(row) for row in rows]}
    finally:
        connection.close()


@app.get("/projects/{project_id}")
def get_project(project_id: str):
    connection = get_db_connection()
    try:
        row = connection.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()

        if row is None:
            raise HTTPException(status_code=404, detail="Project not found.")

        return {"project": dict(row)}
    finally:
        connection.close()


@app.get("/projects/{project_id}/segments")
def get_project_segments(project_id: str):
    connection = get_db_connection()
    try:
        rows = connection.execute(
            """
            SELECT segment_order, start_time, end_time,
                   original_text, translated_text
            FROM transcript_segments
            WHERE project_id = ?
            ORDER BY segment_order
            """,
            (project_id,),
        ).fetchall()
        return {"segments": [dict(row) for row in rows]}
    finally:
        connection.close()


# Must stay at the very bottom, after ALL routes (Problem 4).
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8001")))