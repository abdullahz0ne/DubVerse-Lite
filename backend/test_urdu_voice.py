
from pathlib import Path
import subprocess
import sys

backend_dir = Path(__file__).resolve().parent
model_path = backend_dir / "voices" / "ur_PK-fasih-medium-model.onnx"
output_path = backend_dir / "audio" / "urdu_test.wav"

output_path.parent.mkdir(parents=True, exist_ok=True)

urdu_text = "ڈب ورس لائٹ میں خوش آمدید۔ یہ ایک اردو آواز کا ٹیسٹ ہے۔"

command = [
    sys.executable,
    "-m", "piper",
    "-m", str(model_path),
    "-f", str(output_path),
]

try:
    result = subprocess.run(
        command,
        input=urdu_text.encode("utf-8"),
        capture_output=True,
        timeout=120,
        check=True,
    )

    print("Urdu voice generated successfully!")
    print("Audio file:", output_path)

    if result.stderr:
        print(result.stderr.decode("utf-8", errors="replace"))

except subprocess.CalledProcessError as error:
    print("Voice generation failed.")
    print(error.stderr.decode("utf-8", errors="replace"))

except subprocess.TimeoutExpired:
    print("Voice generation took too long. Please try again.")
