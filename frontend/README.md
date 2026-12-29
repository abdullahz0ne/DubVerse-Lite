# DubVerse Lite frontend

## Local development

Start the FastAPI backend from the `backend` directory:

```powershell
python -m uvicorn main:app --reload --port 8000
```

Then start the frontend from this directory:

```powershell
npm run dev
```

The frontend connects to `http://127.0.0.1:8000` by default. To use a different
backend, set `VITE_API_URL` in a `.env` file before starting or building the
frontend, for example:

```dotenv
VITE_API_URL=https://your-backend.example.com
```

For a deployed frontend, the backend must be reachable from the user's browser
and must allow the frontend's origin in its CORS configuration.
