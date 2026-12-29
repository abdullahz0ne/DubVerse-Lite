
import os
import uuid
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("SYNC_API_KEY")

if not api_key:
    raise RuntimeError("SYNC_API_KEY not found in .env")

url = "https://api.sync.so/v2/generate"

headers = {
    "x-api-key": api_key,
    "Idempotency-Key": str(uuid.uuid4())
}

video_path = "uploads/sync_test_video.mp4"
audio_path = "audio/sync_test_audio.wav"

with open(video_path, "rb") as video, open(audio_path, "rb") as audio:
    files = {
        "video": ("sync_test_video.mp4", video, "video/mp4"),
        "audio": ("sync_test_audio.wav", audio, "audio/wav")
    }

    data = {
        "model": "sync-3"
    }

    print("Submitting video and Urdu audio to Sync Labs...")

    response = requests.post(
        url,
        headers=headers,
        files=files,
        data=data,
        timeout=180
    )

print("HTTP Status:", response.status_code)
print("Response:")

try:
    result = response.json()
    print(result)

    if response.ok:
        print("\nGeneration ID:", result.get("id"))
        print("Generation Status:", result.get("status"))

except ValueError:
    print(response.text)
