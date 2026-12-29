# DubVerse Lite
### AI Video Translator & Multi-Language Lip-Sync Tool

DubVerse Lite is a Final Year Project (FYP) developed to make video content more accessible to people who speak different languages. The system aims to translate video content into multiple languages and provide synchronized audio and lip movements to create a more natural viewing experience.

## Project Overview

Language barriers can prevent people from understanding video content. DubVerse Lite aims to address this problem by providing an AI-powered video translation and dubbing platform.

Users can upload videos, select a target language, and process the content through the system's translation and dubbing workflow.

## Main Objectives

- Reduce language barriers in video content.
- Provide AI-assisted video translation.
- Generate translated audio in the selected language.
- Support multi-language video dubbing.
- Improve the viewing experience through lip synchronization.
- Provide a simple and user-friendly interface.

## Key Features

- Video Upload: Upload video files for processing.
- Language Selection: Select a target language for translation.
- AI-Based Translation: Translate video speech into another language.
- Text-to-Speech: Generate speech in the selected language.
- Audio Synchronization: Synchronize translated audio with video.
- Lip-Sync Support: Aim to match lip movements with translated speech.
- User Interface: Provide an accessible interface for users.

*Note: Features are subject to the current implementation and project development progress.*

## Technologies Used

The project uses the following technologies and tools:

- **Frontend:** [Add your actual frontend technologies]
- **Backend:** Python
- **AI Integration:** [Add the AI models/APIs actually used]
- **Database:** [Add your database technology]
- **Development Environment:** Visual Studio Code
- **Version Control:** Git and GitHub

## Project Structure

```text
DubVerse-Lite/
│
├── backend/
│   ├── main.py
│   ├── Voices/
│   ├── audio/
│   └── uploads/
│
├── frontend/
│
├── .gitignore
└── README.md
```

*The folder structure above is illustrative. Update it to match your actual repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abdullahz0ne/DubVerse-Lite.git
```

### 2. Open the Project

```bash
cd DubVerse-Lite
```

### 3. Set Up the Backend

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the backend folder and add the required configuration values.

Do not upload API keys, passwords, or other private credentials to GitHub.

### 6. Run the Backend

Use the actual startup command configured in your backend. For example, if your application uses FastAPI:

```bash
uvicorn main:app --reload
```

### 7. Run the Frontend

Open a separate terminal, navigate to the frontend folder, install its dependencies, and run the development server using the command specified in its `package.json`.

## Development Team

**Project Name:** DubVerse Lite  
**Project Type:** Final Year Project (FYP)  
**Degree Program:** BS Software Engineering Technology  
**University:** Punjab Tianjin University of Technology (PTUT), Lahore, Pakistan

## Future Enhancements

- Support for additional languages.
- Improved AI-generated voice quality.
- More accurate lip synchronization.
- Faster video processing.
- Cloud-based video processing.
- Improved user experience and accessibility.

## Project Repository

GitHub: https://github.com/abdullahz0ne/DubVerse-Lite

---

**DubVerse Lite – Breaking Language Barriers Through AI-Powered Video Translation.**