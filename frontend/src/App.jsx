import { useState } from "react";
import "./App.css";

// The main React component.
export default function App() {

    // Stores the uploaded video file.
    const [file, setFile] = useState(null);

    // Stores the user's question.
    const [question, setQuestion] = useState("");

    // Stores the JSON response from FastAPI.
    const [data, setData] = useState(null);

    // Tracks whether the backend is processing a video.
    const [loading, setLoading] = useState(false);

    // Stores any error message.
    const [error, setError] = useState("");

    // Runs when the user submits the form.
    async function handleSubmit(event) {

        // Prevent the browser from refreshing the page.
        event.preventDefault();

        // Check that both inputs are provided.
        if (!file || !question.trim()) {
            setError("Upload a video and enter a question.");
            return;
        }

        // Clear previous results and errors.
        setError("");
        setData(null);

        // Indicate that analysis has started.
        setLoading(true);

        // Create the data to send to FastAPI.
        const formData = new FormData();

        formData.append("file", file);
        formData.append("question", question);

        try {

            // Send the video and question to our backend.
            const response = await fetch("/analyze", {
                method: "POST",
                body: formData
            });

            // Check whether the request succeeded.
            if (!response.ok) {
                throw new Error(
                    `Analysis failed: ${response.status}`
                );
            }

            // Convert the JSON response into a JavaScript object.
            const result = await response.json();

            // Save the response in React state.
            setData(result);

        } catch (err) {

            // Display an error if the request fails.
            setError(err.message);

        } finally {

            // Stop the loading state.
            setLoading(false);
        }
    }

    return (
        <main className="dashboard">

            <header>
                <h1>VisionGuard</h1>
                <p>AI-powered video intelligence</p>
            </header>

            {/* Video upload and question form */}
            <form onSubmit={handleSubmit} className="panel">

                <label htmlFor="video">Upload MP4 video</label>

                <input
                    id="video"
                    type="file"
                    accept=".mp4"
                    required
                    onChange={e => setFile(e.target.files[0])}
                />

                <label htmlFor="question">
                    Ask a question about your video
                </label>

                <input
                    id="question"
                    type="text"
                    value={question}
                    required
                    onChange={e => setQuestion(e.target.value)}
                    placeholder="What color is the car?"
                />

                <button type="submit" disabled={loading}>
                    {loading ? "Analyzing video..." : "Analyze video"}
                </button>

            </form>

            {/* Show an error only if one exists. */}
            {error && <p className="error">{error}</p>}

            {/* Show loading information during processing. */}
            {loading && (
                <p>Running detection, tracking and AI analysis...</p>
            )}

            {/* Show results only after receiving data. */}
            {data && (
                <section>

                    <h2>Analysis results</h2>

                    <p>Analysis ID: {data.video_id}</p>

                    <p>Question: {data.question}</p>

                    {/* Object statistics */}
                    {data.tracking && (
                        <div className="stats">

                            <article className="panel">
                                <h3>Total tracked IDs</h3>
                                <strong>{data.tracking.total_objects}</strong>
                            </article>

                            {Object.entries(
                                data.tracking.class_counts
                            ).map(([name, count]) => (
                                <article className="panel" key={name}>
                                    <h3>{name}</h3>
                                    <strong>{count}</strong>
                                </article>
                            ))}

                        </div>
                    )}

                    {/* Annotated video and heatmap */}
                    <div className="visuals">

                        {data.annotated_video && (
                            <article className="panel">
                                <h3>Annotated video</h3>

                                <video
                                    src={data.annotated_video}
                                    controls
                                />
                            </article>
                        )}

                        {data.heatmap && (
                            <article className="panel">
                                <h3>Activity heatmap</h3>

                                <img
                                    src={data.heatmap}
                                    alt="Video activity heatmap"
                                />
                            </article>
                        )}

                    </div>

                    <h2>Retrieved visual evidence</h2>

                    <div className="evidence-grid">

                        {data.results.map((result, index) => (

                            <article className="panel" key={index}>

                                {result.image && (
                                    <img
                                        src={`data:image/jpeg;base64,${result.image}`}
                                        alt="Retrieved video frame"
                                    />
                                )}

                                <h3>{result.answer}</h3>

                                <p>
                                    Timestamp: {result.timestamp.toFixed(2)}s
                                </p>

                                <p>
                                    Similarity: {result.similarity.toFixed(3)}
                                </p>

                            </article>
                        ))}

                    </div>

                </section>
            )}

        </main>
    );
}