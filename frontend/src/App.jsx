
import { useEffect, useRef, useState } from "react";
import "./App.css";
const API = (import.meta.env.VITE_API_URL || "https://dubverse-lite-backend.onrender.com").replace(/\/$/, "");
const MAX_BYTES = 100 * 1024 * 1024;
const EXTENSIONS = [".mp4", ".mov", ".webm", ".mkv"];

function getSavedFilename(data) {
  return (
    data?.saved_filename ||
    data?.filename ||
    data?.file_name ||
    data?.stored_filename ||
    ""
  );
}

function getRequestErrorMessage(error, fallback) {
  if (error instanceof TypeError) {
    return `Could not connect to the backend at ${API}. Check that the backend is running and allows this website's origin.`;
  }

  return error.message || fallback;
}

export default function App() {
  const inputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [savedFilename, setSavedFilename] = useState("");
  const [projectId, setProjectId] = useState("");
  const [videoDuration, setVideoDuration] = useState(0);
  const [lipSyncStatus, setLipSyncStatus] = useState("idle");

  const [status, setStatus] = useState("idle");
  const [message, setMessage] = useState("");
  const [resultUrl, setResultUrl] = useState("");
  const [downloadName, setDownloadName] = useState("dubverse-urdu.mp4");
  const [dragging, setDragging] = useState(false);

  const busy =
    status === "uploading" ||
    status === "processing" ||
    lipSyncStatus === "processing";

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
      if (resultUrl) URL.revokeObjectURL(resultUrl);
    };
  }, [preview, resultUrl]);

  function selectFile(next) {
    if (!next) return;

    const ext = `.${next.name.split(".").pop().toLowerCase()}`;

    if (!EXTENSIONS.includes(ext)) {
      setStatus("error");
      setMessage("Choose an MP4, MOV, WEBM, or MKV video.");
      return;
    }

    if (next.size > MAX_BYTES) {
      setStatus("error");
      setMessage("The maximum upload size is 100 MB.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);
    if (resultUrl) URL.revokeObjectURL(resultUrl);

    setFile(next);
    setPreview(URL.createObjectURL(next));
    setResultUrl("");

    setSavedFilename("");
    setProjectId("");
    setVideoDuration(0);
    setLipSyncStatus("idle");

    setStatus("idle");
    setMessage("Video selected. Upload it to continue.");
  }

  async function upload() {
    if (!file) return;

    setStatus("uploading");
    setMessage("Uploading video to the server…");

    try {
      const form = new FormData();
      form.append("video", file);

      const res = await fetch(`${API}/upload`, {
        method: "POST",
        body: form,
      });

      const data = await res.json().catch(() => ({}));

      if (!res.ok) {
        throw new Error(
          data.detail || data.message || `Upload failed (${res.status}).`
        );
      }

      const name = getSavedFilename(data);

      if (!name) {
        throw new Error(
          "Upload succeeded, but no saved filename was returned."
        );
      }

      if (!data.project_id) {
        throw new Error(
          "Upload succeeded, but the backend did not return a project ID."
        );
      }

      setSavedFilename(name);
      setProjectId(data.project_id);
      setStatus("ready");
      setMessage("Upload complete. Ready to generate your Urdu voiceover.");
    } catch (e) {
      setStatus("error");
      setMessage(getRequestErrorMessage(e, "Upload failed."));
    }
  }

  async function generateDub() {
    if (!savedFilename) return;

    if (resultUrl) URL.revokeObjectURL(resultUrl);

    setResultUrl("");
    setLipSyncStatus("idle");
    setStatus("processing");

    setMessage(
      "Transcribing, translating, and generating Urdu speech. This may take a few minutes."
    );

    try {
      const res = await fetch(
        `${API}/dub-workflow/${encodeURIComponent(savedFilename)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target_language: "ur" }),
        }
      );

      if (!res.ok) {
        let detail = `Dubbing failed (${res.status}).`;

        try {
          const data = await res.json();
          detail = data.detail || data.message || detail;
        } catch (parseError) {
          console.warn(
            "Unable to parse dubbing error response.",
            parseError
          );
        }

        throw new Error(detail);
      }

      const blob = await res.blob();

      if (!blob.size) {
        throw new Error("The backend returned an empty video.");
      }

      const nextDownloadName = `dubverse-urdu-${Date.now()}.mp4`;

      setResultUrl(URL.createObjectURL(blob));
      setDownloadName(nextDownloadName);
      setStatus("done");
      setMessage(
        "Your Urdu voiceover is ready. You can now apply lip-sync."
      );
    } catch (e) {
      setStatus("error");
      setMessage(
        getRequestErrorMessage(
          e,
          "Dubbing failed. Check the backend terminal for details."
        )
      );
    }
  }

  // This function must remain outside generateDub().
  async function applyLipSync() {
    if (
      !projectId ||
      videoDuration === 0 ||
      videoDuration > 15 ||
      status !== "done"
    ) {
      return;
    }

    setLipSyncStatus("processing");
    setMessage("Applying AI lip-sync. This may take a few minutes.");

    try {
      const res = await fetch(
        `${API}/projects/${encodeURIComponent(projectId)}/lipsync`,
        { method: "POST" }
      );

      if (!res.ok) {
        let detail = `Lip-sync failed (${res.status}).`;

        try {
          const data = await res.json();
          detail = data.detail || data.message || detail;
        } catch (parseError) {
          console.warn(
            "Unable to parse lip-sync error response.",
            parseError
          );
        }

        throw new Error(detail);
      }

      const blob = await res.blob();

      if (!blob.size) {
        throw new Error(
          "The backend returned an empty lip-synced video."
        );
      }

      if (resultUrl) URL.revokeObjectURL(resultUrl);

      setResultUrl(URL.createObjectURL(blob));
      setDownloadName(`dubverse-lipsynced-${Date.now()}.mp4`);
      setLipSyncStatus("done");
      setMessage("AI lip-sync completed successfully.");
    } catch (e) {
      setLipSyncStatus("error");
      setMessage(getRequestErrorMessage(e, "Lip-sync failed."));
    }
  }

  function reset() {
    if (preview) URL.revokeObjectURL(preview);
    if (resultUrl) URL.revokeObjectURL(resultUrl);

    setFile(null);
    setPreview("");
    setSavedFilename("");
    setProjectId("");
    setVideoDuration(0);
    setLipSyncStatus("idle");
    setResultUrl("");
    setDownloadName("dubverse-urdu.mp4");

    setStatus("idle");
    setMessage("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  const size = file
    ? (file.size / (1024 * 1024)).toFixed(1)
    : "0";

  return (
    <div className="app">
      <header className="nav">
        <a className="brand" href="#top">
          <span className="logo">
            D<span>V</span>
          </span>
          <span>
            DubVerse <em>Lite</em>
          </span>
        </a>

        <div className="nav-right">
          <span className="local">
            <i /> Cloud prototype
          </span>
          <a
            className="docs"
            href={`${API}/docs`}
            target="_blank"
            rel="noreferrer"
          >
            API docs ↗
          </a>
        </div>
      </header>

      <main id="top">
        <section className="hero">
          <div className="eyebrow">
            <span /> AI VIDEO LOCALIZATION
          </div>

          <h1>
            Your video.
            <br />
            <b>Another language.</b>
          </h1>

          <p>
            Turn English speech into an Urdu voiceover. Upload a clip,
            generate your dub, and preview the result — all through your
            local backend.
          </p>

          <div className="steps">
            <span><b>01</b> Transcribe</span>
            <span><b>02</b> Translate</span>
            <span><b>03</b> Generate voice</span>
          </div>
        </section>

        <section className="workspace">
          <div className="work-heading">
            <div>
              <div className="eyebrow tiny">WORKSPACE</div>
              <h2>Create a dub</h2>
            </div>

            <div className="language-pill">
              English <b>→</b> Urdu
            </div>
          </div>

          <div className="columns">
            <section className="panel">
              <div className="panel-heading">
                <span className="num">01</span>
                <div>
                  <h3>Source video</h3>
                  <p>Choose the clip you want to localize.</p>
                </div>
              </div>

              {!file ? (
                <button
                  className={`dropzone ${dragging ? "dragging" : ""}`}
                  onClick={() => inputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    selectFile(e.dataTransfer.files?.[0]);
                  }}
                >
                  <span className="upload-icon">↑</span>
                  <strong>Drop your video here</strong>
                  <span>
                    or <u>browse files</u>
                  </span>
                  <small>MP4, MOV, WEBM, MKV · Up to 100 MB</small>
                </button>
              ) : (
                <div className="chosen">
                  {preview && (
                    <video
                      src={preview}
                      controls
                      className="preview"
                      onLoadedMetadata={(e) => {
                        const duration = e.currentTarget.duration;
                        setVideoDuration(
                          Number.isFinite(duration) ? duration : 0
                        );
                      }}
                    />
                  )}

                  <div className="file-row">
                    <span className="file-badge">VID</span>

                    <div className="file-name">
                      <strong title={file.name}>{file.name}</strong>
                      <small>{size} MB</small>
                    </div>

                    <button
                      className="link-btn"
                      onClick={reset}
                      disabled={busy}
                    >
                      Change
                    </button>
                  </div>
                </div>
              )}

              <input
                ref={inputRef}
                className="hidden"
                type="file"
                accept=".mp4,.mov,.webm,.mkv,video/*"
                onChange={(e) => selectFile(e.target.files?.[0])}
              />

              <div className="language-grid">
                <div>
                  <label>Source language</label>
                  <div className="language-box">
                    <span className="lang-icon">EN</span>
                    English <small>Auto-detect</small>
                  </div>
                </div>

                <span className="arrow">→</span>

                <div>
                  <label>Target language</label>
                  <div className="language-box">
                    <span className="lang-icon ur">اردو</span>
                    Urdu
                  </div>
                </div>
              </div>

              <div className="actions">
                <button
                  className="btn secondary"
                  disabled={!file || busy || !!savedFilename}
                  onClick={upload}
                >
                  {status === "uploading" ? (
                    <>
                      <i className="spinner" /> Uploading…
                    </>
                  ) : savedFilename ? (
                    "✓ Uploaded"
                  ) : (
                    "Upload video"
                  )}
                </button>

                <button
                  className="btn primary"
                  disabled={!savedFilename || busy}
                  onClick={generateDub}
                >
                  {status === "processing" ? (
                    <>
                      <i className="spinner" /> Generating…
                    </>
                  ) : (
                    <>
                      Generate Urdu dub <b>↗</b>
                    </>
                  )}
                </button>
              </div>

              <div className="privacy">
                ⌑ &nbsp; Video is sent to the DubVerse Lite backend.
              </div>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <span className="num">02</span>
                <div>
                  <h3>Your dubbed video</h3>
                  <p>Preview and download your result.</p>
                </div>
              </div>

              {resultUrl ? (
                <div className="result">
                  <video
                    className="result-video"
                    src={resultUrl}
                    controls
                  />

                  <p className="success">
                    ✓ &nbsp; Dub generated successfully
                  </p>

                  <a
                    className="btn primary download"
                    href={resultUrl}
                    download={downloadName}
                  >
                    Download MP4 <b>↓</b>
                  </a>

                  <button
                    className="btn secondary download"
                    onClick={applyLipSync}
                    disabled={
                      busy ||
                      !projectId ||
                      videoDuration === 0 ||
                      videoDuration > 15 ||
                      lipSyncStatus === "done"
                    }
                  >
                    {lipSyncStatus === "processing" ? (
                      <>
                        <i className="spinner" /> Applying Lip-Sync…
                      </>
                    ) : lipSyncStatus === "done" ? (
                      "✓ Lip-Sync Applied"
                    ) : (
                      <>
                        Apply Lip-Sync <b>↗</b>
                      </>
                    )}
                  </button>

                  {videoDuration > 15 && (
                    <p className="message error">
                      Lip-sync supports videos up to 15 seconds.
                    </p>
                  )}
                </div>
              ) : (
                <div
                  className={`empty ${
                    status === "processing" ? "working" : ""
                  }`}
                >
                  {status === "processing" ? (
                    <>
                      <div className="orbit">
                        <span />
                      </div>

                      <strong>Working on your dub</strong>
                      <p>
                        Transcribing, translating, and generating voice.
                      </p>

                      <div className="progress">
                        <i />
                      </div>

                      <small>
                        Time depends on clip length and CPU speed.
                      </small>
                    </>
                  ) : (
                    <>
                      <div className="film">
                        <span>A</span>
                        <span>ا</span>
                        <b>▶</b>
                      </div>

                      <strong>Your result will appear here</strong>
                      <p>
                        Upload a video, then generate your Urdu voiceover.
                      </p>
                    </>
                  )}
                </div>
              )}

              {message && (
                <div
                  className={`message ${
                    status === "error"
                      ? "error"
                      : status === "done"
                      ? "good"
                      : ""
                  }`}
                  role="status"
                >
                  <b>
                    {status === "error"
                      ? "!"
                      : status === "done"
                      ? "✓"
                      : "•"}
                  </b>
                  <span>{message}</span>
                </div>
              )}
            </section>
          </div>
        </section>

        <section className="pipeline">
          <div className="eyebrow tiny">UNDER THE HOOD</div>
          <h2>From speech to another language</h2>

          <div className="pipeline-grid">
            <article>
              <span>01</span>
              <h3>Transcribe</h3>
              <p>Whisper converts English speech into timestamped text.</p>
              <small>FASTER-WHISPER</small>
            </article>

            <article>
              <span>02</span>
              <h3>Translate</h3>
              <p>Gemini AI translates each English segment into Urdu.</p>
              <small>GEMINI AI</small>
            </article>

            <article>
              <span>03</span>
              <h3>Generate voice</h3>
              <p>Piper synthesizes the Urdu voiceover audio.</p>
              <small>PIPER TTS</small>
            </article>

            <article>
              <span>04</span>
              <h3>Export</h3>
              <p>FFmpeg combines the original video and new audio.</p>
              <small>FFMPEG</small>
            </article>
          </div>

         
        </section>
      </main>

      <footer>
        <a className="brand footer-brand" href="#top">
          <span className="logo">
            D<span>V</span>
          </span>
          <span>
            DubVerse <em>Lite</em>
          </span>
        </a>

        <span>AI-powered video localization · Student prototype</span>
        <span>React + FastAPI</span>
      </footer>
    </div>
  );
}
