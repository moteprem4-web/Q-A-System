from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import dill, os, sqlite3
from datetime import datetime
import torch
import torch.nn as nn

# ------------------------------------------------------------
# ✅ Define model class (must match your training code)
# ------------------------------------------------------------
class SimpleRNN(nn.Module):
    def __init__(self, input_size=128, hidden_size=64, output_size=10):
        super(SimpleRNN, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out


# ------------------------------------------------------------
# ✅ FastAPI setup
# ------------------------------------------------------------
app = FastAPI(title="Question Answer System")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "trained_qa_model3.pkl")
DB_PATH = os.path.join(BASE_DIR, "qa_history.db")

# ------------------------------------------------------------
# ✅ Initialize SQLite Database
# ------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_to_db(question, answer):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO questions (question, answer, timestamp) VALUES (?, ?, ?)",
                (question, answer, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

init_db()
print("✅ SQLite database ready")

# ------------------------------------------------------------
# ✅ Load trained model
# ------------------------------------------------------------
model = None
print("🔍 Checking model path:", MODEL_PATH)
print("📦 File exists:", os.path.exists(MODEL_PATH))

try:
    with open(MODEL_PATH, "rb") as f:
        model = dill.load(f)
    print("✅ Model loaded successfully:", type(model))
except Exception as e:
    print("❌ Error loading model:", e)
    model = None

# ------------------------------------------------------------
# ✅ FastAPI routes
# ------------------------------------------------------------
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "answer": None})

@app.post("/", response_class=HTMLResponse)
async def ask_question(request: Request, question: str = Form(...)):
    if model is None:
        answer = "Model not available."
    else:
        try:
            # Predict using your loaded model
            if callable(model):
                answer = model(question)
            elif hasattr(model, "predict"):
                answer = model.predict([question])[0]
            elif hasattr(model, "answer"):
                answer = model.answer(question)
            else:
                answer = "No valid prediction method found in the model."
        except Exception as e:
            answer = f"⚠️ Error during prediction: {e}"

    # Save Q&A to SQLite
    save_to_db(question, str(answer))

    return templates.TemplateResponse("index.html", {
        "request": request,
        "question": question,
        "answer": answer
    })

@app.get("/history")
def get_history():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT question, answer, timestamp FROM questions ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()
    return {"history": [{"question": r[0], "answer": r[1], "timestamp": r[2]} for r in rows]}
