
import argostranslate.package

# Download the list of available translation models
argostranslate.package.update_package_index()

packages = argostranslate.package.get_available_packages()

# Find an English-to-Urdu model
matches = [
    package for package in packages
    if package.from_code == "en"
    and package.to_code == "ur"
]

if not matches:
    print("English-to-Urdu model is not available.")
else:
    package = matches[0]
    print("Model found:", package.from_code, "to", package.to_code)
    print("Downloading and installing model...")

    download_path = package.download()
    argostranslate.package.install_from_path(download_path)

    print("English-to-Urdu model installed successfully!")
