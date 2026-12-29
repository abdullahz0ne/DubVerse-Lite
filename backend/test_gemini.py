import os
from dotenv import load_dotenv
from google import genai

# Load the API key from backend/.env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found in the .env file.")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Test English-to-Urdu translation
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=(
        "Translate this English sentence into natural, conversational Urdu. "
        "Preserve the names Ross and Phoebe. Return only the Urdu translation:\n"
        "Ross, Phoebe is my girlfriend. We tell each other everything."
    )
)

print("Gemini connection successful!")
print("Urdu translation:")
print(response.text)