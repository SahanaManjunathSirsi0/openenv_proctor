# 🎓 ProctorAI OpenEnv

**AI-Powered Exam Proctoring Environment (OpenEnv Compliant)**

🚀 A real-world reinforcement learning environment that simulates **AI-based online exam proctoring**, designed using the **OpenEnv standard** for next-generation intelligent agents.

---

## 🌟 Overview

ProctorAI is an **OpenEnv-compliant environment** that simulates exam monitoring scenarios where an AI agent detects and evaluates suspicious behavior such as:

* 👀 Gaze deviation
* 🔄 Tab switching
* 📱 Unauthorized object usage
* ⚠️ Suspicious activity patterns

The agent interacts with the environment step-by-step and produces a **risk score + final verdict**.

---

## 🧠 Key Features

✅ Real-world simulation (NOT a toy problem)
✅ Fully compliant with OpenEnv specification
✅ Multi-level tasks: Easy, Medium, Hard
✅ Deterministic grading system (0.0 – 1.0)
✅ Reward shaping with partial progress signals
✅ FastAPI-based interactive environment
✅ Docker-ready for deployment
✅ Hugging Face Spaces compatible

---

## 🏗️ Project Structure

```
openenv-proctor-final/
│
├── openenv_proctor/
│   ├── app.py              # FastAPI app
│   ├── environment/        # Core environment logic
│   ├── tasks/              # Task definitions (easy/medium/hard)
│   ├── graders/            # Evaluation logic
│   └── models/             # Typed models
│
├── baseline.py             # Baseline agent script
├── reward.py               # Reward function
├── openenv.yaml            # OpenEnv specification
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/openenv_proctor.git
cd openenv_proctor
```

### 2️⃣ Create virtual environment

```bash
py -3.11 -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

```bash
uvicorn openenv_proctor.app:app --reload
```

---

## 🌐 API Access

Open in browser:

👉 http://127.0.0.1:8000/docs

Interactive Swagger UI will appear.

---

## 🔌 API Endpoints

| Method | Endpoint                 | Description                  |
| ------ | ------------------------ | ---------------------------- |
| POST   | `/reset`                 | Start a new session          |
| POST   | `/step`                  | Perform one environment step |
| GET    | `/state/{session_token}` | Get full environment state   |
| GET    | `/grade/{session_token}` | Get final evaluation         |

---

## 🎯 Tasks

The environment includes **3 difficulty levels**:

* 🟢 `task_easy` → Basic detection
* 🟡 `task_medium` → Moderate complexity
* 🔴 `task_hard` → Advanced behavior analysis

---

## 🎁 Reward Function

* Continuous reward shaping
* Encourages correct detection behavior
* Penalizes incorrect or missed detections
* Supports partial progress scoring

---

## 🤖 Baseline Agent

Run the baseline agent:

```bash
python baseline.py
```

✔ Demonstrates end-to-end interaction
✔ Produces reproducible results

---

## 📊 Example Workflow

1. Call `/reset` → get session token
2. Call `/step` multiple times
3. Monitor `/state`
4. Call `/grade` → final score

---

## 🐳 Docker Support

Build and run:

```bash
docker build -t proctorai .
docker run -p 8000:8000 proctorai
```

---

## ☁️ Deployment

Ready for:

* Hugging Face Spaces
* Cloud deployment
* API hosting

---

## 📌 Why This Project Stands Out

✔ Real-world application (AI monitoring system)
✔ Clean architecture & modular design
✔ Strong OpenEnv compliance
✔ End-to-end working pipeline
✔ Production-ready structure

---

## 🎥 Demo (Add your link here)

👉 *[Insert demo video link]*

---

## 👩‍💻 Author

**Sahana Manjunath Sirsi**
Information Science Student | AI Enthusiast

---

## ⭐ Show Your Support

If you like this project:

* ⭐ Star the repo
* 🍴 Fork it
* 📢 Share it

---

## 🚀 Future Improvements

* Real-time webcam integration
* Advanced ML-based detection
* Dashboard visualization
* Multi-agent evaluation

---

# 🏁 Final Note

This project demonstrates how **AI + Reinforcement Learning + Real-world simulation** can be combined to build intelligent monitoring systems using OpenEnv.

---
