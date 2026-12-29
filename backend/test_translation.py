
import argostranslate.translate

# Test English-to-Urdu translation
english_text = "Welcome to DubVerse Lite. This tool translates videos into different languages."

translated_text = argostranslate.translate.translate(
    english_text,
    "en",
    "ur"
)

print("English:", english_text)
print("Urdu:", translated_text)
