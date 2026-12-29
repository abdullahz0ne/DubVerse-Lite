import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("SYNC_API_KEY")

generation_id = "9a321aec-3010-45d9-8878-e8efc76425d3"

headers = {"x-api-key": api_key}

# Get the completed generation details
response = requests.get(
    f"https://api.sync.so/v2/generate/{generation_id}",
    headers=headers,
    timeout=90
)

response.raise_for_status()
result = response.json()

if result.get("status") != "COMPLETED":
    raise RuntimeError("Generation is not completed yet.")

output_url = result.get("outputUrl")

if not output_url:
    raise RuntimeError("Output video URL was not provided.")

# Download the generated video
print("Downloading lip-synced video...")

video_response = requests.get(
    output_url,
    stream=True,
    timeout=180
)

video_response.raise_for_status()

output_path = "uploads/sync_lipsync_output.mp4"

with open(output_path, "wb") as video_file:
    for chunk in video_response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            video_file.write(chunk)

print("Download completed!")
print("Saved to:", output_path)