from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from html import escape
import sys


# --------------------------------------------------
# 1. LOAD CINEMATOGRAPHY DATABASE
# --------------------------------------------------

PROJECT_DIR = Path(__file__).parent

# Each database entry contains a technique name, category,
# associated keywords, and an explanation of its creative effect.

TECHNIQUES = [
    line.split("|")
    for line in (PROJECT_DIR / "techniques.txt").read_text().splitlines()
    if line.strip()
]


# --------------------------------------------------
# 2. TF-IDF VECTORIZATION
# --------------------------------------------------

# Convert text into numerical vectors using individual
# words and two-word phrases.

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True
)

# Include the associated keywords twice to give emotional
# and descriptive vocabulary additional influence.

technique_vectors = vectorizer.fit_transform([
    f"{name} {tags} {tags} {explanation}"
    for name, category, tags, explanation in TECHNIQUES
])


# --------------------------------------------------
# 3. RECOMMENDATION ALGORITHM
# --------------------------------------------------

def recommend(scene):
    """
    Match a scene description with cinematography techniques.

    Returns up to three recommendations from distinct
    categories, ranked by cosine similarity.
    """

    # Convert the user's input into a numerical vector.
    scene_vector = vectorizer.transform([scene])

    # Compare the scene with every technique in the database.
    scores = cosine_similarity(
        scene_vector,
        technique_vectors
    )[0]

    recommendations = []
    used_categories = set()

    # Rank techniques from highest to lowest similarity.
    ranked_indices = sorted(
        range(len(TECHNIQUES)),
        key=lambda index: -scores[index]
    )

    for index in ranked_indices:

        name, category, tags, explanation = TECHNIQUES[index]
        score = scores[index]

        # Stop if there are no remaining positive matches.
        if score <= 0:
            break

        # Avoid recommending multiple techniques
        # from the same category.
        if category in used_categories:
            continue

        recommendations.append(
            (name, category, explanation, float(score))
        )

        used_categories.add(category)

        # Return a maximum of three recommendations.
        if len(recommendations) == 3:
            break

    return recommendations


# --------------------------------------------------
# 4. WEB APPLICATION BACKEND
# --------------------------------------------------

class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        """Process user input and display the recommendations."""

        # Retrieve the scene description from the browser.
        scene = parse_qs(
            self.path.partition("?")[2]
        ).get("scene", [""])[0][:2000]

        # Generate recommendations using the NLP model.
        results = recommend(scene)

        # Convert recommendations into HTML elements.
        cards = "".join(
            f"""
            <article>
                <small>
                    {escape(category)} · similarity {score:.3f}
                </small>

                <h2>{escape(name)}</h2>

                <p>{escape(explanation)}</p>
            </article>
            """
            for name, category, explanation, score in results
        )

        # Display a helpful message when no matches are found.
        if scene and not cards:
            cards = """
            <p>
                No matching techniques. Try describing the mood
                or visual action more specifically.
            </p>
            """


        # --------------------------------------------------
        # 5. WEB APPLICATION INTERFACE (HTML AND CSS)
        # --------------------------------------------------

        page = f"""
        <!doctype html>
        <html>

        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width">

            <title>From Scene to Shot</title>

            <style>

                body {{
                    background: #001C57;
                    color: #FFFFFF;
                    font: 17px system-ui;
                    max-width: 850px;
                    margin: 45px auto;
                    padding: 20px;
                }}

                h1 {{
                    font-size: 46px;
                    letter-spacing: -2px;
                }}

                small {{
                    color: #e5bd83;
                }}

                textarea {{
                    box-sizing: border-box;
                    width: 100%;
                    background: #102E68;
                    color: white;
                    padding: 16px;
                    font: inherit;
                    border: 1px solid #777;
                    margin-top: 12px;
                    display: block;
                }}

                button {{
                    background: #B8D8F5;
                    color: #111;
                    padding: 12px 22px;
                    border: 0;
                    font-weight: bold;
                    margin: 12px 0;
                }}

                article {{
                    border-top: 1px solid #40598C;
                    padding: 18px 0;
                }}

                h2 {{
                    margin: 8px 0;
                }}

                p {{
                    line-height: 1.5;
                }}

                footer {{
                    color: #aaa;
                    font-size: 13px;
                }}

            </style>
        </head>

        <body>

            <small>CPSC 1710 / CINEMATOGRAPHY RECOMMENDER</small>

            <h1>From Scene to Shot.</h1>

            <p>Describe the feeling. Explore the technique.</p>

            <form>
                <label for="scene">
                    Scene description or intended mood
                </label>

                <textarea id="scene" name="scene" rows="4"
                    placeholder="A character walks alone through an empty city at night, feeling isolated.">{escape(scene)}</textarea>

                <button>Explore techniques</button>
            </form>

            {cards}

            <footer>
                TF-IDF + cosine similarity ·
                {len(TECHNIQUES)} curated entries ·
                up to three distinct categories.
                Similarity is not confidence.
                Suggestions are possibilities, not rules.
            </footer>

        </body>
        </html>
        """

        # Send the completed HTML page to the browser.
        self.send_response(200)

        self.send_header(
            "Content-Type",
            "text/html; charset=utf-8"
        )

        self.end_headers()
        self.wfile.write(page.encode())


# --------------------------------------------------
# 6. APPLICATION STARTUP
# --------------------------------------------------

if __name__ == "__main__":

    # Allow recommendations directly from Terminal.
    if len(sys.argv) > 1:

        scene = " ".join(sys.argv[1:])

        for name, category, explanation, score in recommend(scene):

            print(
                f"{name} ({category}, {score:.3f}): "
                f"{explanation}"
            )

    # Otherwise, launch the local web application.
    else:

        print("Open http://127.0.0.1:8501")

        server = ThreadingHTTPServer(
            ("127.0.0.1", 8501),
            Handler
        )

        server.serve_forever()
