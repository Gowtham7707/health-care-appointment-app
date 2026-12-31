import os
import json
import base64
import requests
from datetime import date
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import boto3

load_dotenv()

def load_app_config():
    """Loads local .env first; falls back to AWS SSM Parameter Store in EC2/EKS."""
    cfg = {
        "DB_HOST": os.getenv("DB_HOST"),
        "DB_PORT": os.getenv("DB_PORT", "5432"),
        "DB_USER": os.getenv("DB_USER"),
        "DB_PASSWORD": os.getenv("DB_PASSWORD"),
        "DB_NAME": os.getenv("DB_NAME", "hospital_db"),
        "DB_SSL": os.getenv("DB_SSL", "false"),
        "APP_VERSION": os.getenv("APP_VERSION", "v2.0-PROD"),
        "AI_PROVIDER": os.getenv("AI_PROVIDER", "local"),
        "DATASET_SOURCE": os.getenv("DATASET_SOURCE", "local"),
        "S3_BUCKET": os.getenv("S3_BUCKET", ""),
        "S3_DATASET_KEY": os.getenv("S3_DATASET_KEY", "medical_dataset.json"),
        "OLLAMA_URL": os.getenv("OLLAMA_URL", "http://localhost:11434"),
        "OLLAMA_VISION_MODEL": os.getenv("OLLAMA_VISION_MODEL", "llama3.2-vision"),
        "OLLAMA_EMBED_MODEL": os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        "BEDROCK_MODEL_ID": os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
        "BEDROCK_EMBED_MODEL_ID": os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
        "AWS_REGION": os.getenv("AWS_REGION", "ap-south-1"),
    }

    if not cfg["DB_HOST"]:
        prefix = os.getenv("SSM_PREFIX", "/healthcare/prod")
        try:
            ssm = boto3.client("ssm", region_name=cfg["AWS_REGION"])
            keys = [
                "DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD", "DB_NAME",
                "DB_SSL", "AI_PROVIDER", "DATASET_SOURCE", "S3_BUCKET", "BEDROCK_MODEL_ID"
            ]
            resp = ssm.get_parameters(Names=[f"{prefix}/{k}" for k in keys], WithDecryption=True)
            for p in resp.get("Parameters", []):
                k = p["Name"].split("/")[-1]
                if not cfg.get(k):
                    cfg[k] = p["Value"]
            print("Loaded configuration from AWS SSM Parameter Store.")
        except Exception as e:
            print(f"SSM lookup skipped (Local Mode): {e}")

    return cfg

CFG = load_app_config()

def get_db_connection():
    return psycopg2.connect(
        host=CFG["DB_HOST"] or "localhost",
        port=CFG["DB_PORT"],
        user=CFG["DB_USER"] or "postgres",
        password=CFG["DB_PASSWORD"] or "localpass",
        dbname=CFG["DB_NAME"],
        sslmode="require" if str(CFG["DB_SSL"]).lower() == "true" else "prefer"
    )

def load_medical_dataset() -> list[dict]:
    """Reads dataset from local JSON file OR Amazon S3 bucket."""
    if CFG["DATASET_SOURCE"].lower() == "s3" and CFG["S3_BUCKET"]:
        print(f"Fetching dataset from s3://{CFG['S3_BUCKET']}/{CFG['S3_DATASET_KEY']}")
        s3 = boto3.client("s3", region_name=CFG["AWS_REGION"])
        obj = s3.get_object(Bucket=CFG["S3_BUCKET"], Key=CFG["S3_DATASET_KEY"])
        return json.loads(obj["Body"].read().decode("utf-8"))

    local_path = os.path.join(os.path.dirname(__file__), "data", "medical_dataset.json")
    if os.path.exists(local_path):
        with open(local_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def normalize_vector(vec: list[float], target_dim: int = 1024) -> list[float]:
    if len(vec) >= target_dim:
        return vec[:target_dim]
    return vec + [0.0] * (target_dim - len(vec))

def get_embedding(text: str) -> list[float]:
    """Generates 1024-d vector embeddings via AWS Bedrock Titan V2 or Local Ollama."""
    if CFG["AI_PROVIDER"].lower() == "aws":
        bedrock = boto3.client("bedrock-runtime", region_name=CFG["AWS_REGION"])
        body = json.dumps({"inputText": text, "dimensions": 1024, "normalize": True})
        res = bedrock.invoke_model(modelId=CFG["BEDROCK_EMBED_MODEL_ID"], body=body)
        return normalize_vector(json.loads(res["body"].read())["embedding"], 1024)

    res = requests.post(
        f"{CFG['OLLAMA_URL']}/api/embeddings",
        json={"model": CFG["OLLAMA_EMBED_MODEL"], "prompt": text},
        timeout=30
    )
    res.raise_for_status()
    return normalize_vector(res.json()["embedding"], 1024)

def invoke_vision_llm(system_prompt: str, user_text: str, image_base64: str | None = None) -> dict:
    """Calls AWS Bedrock (Amazon Nova Pro / Claude) or Local Ollama Vision/Text."""
    clean_b64 = image_base64.split(",")[-1] if image_base64 else None

    if CFG["AI_PROVIDER"].lower() == "aws":
        bedrock = boto3.client("bedrock-runtime", region_name=CFG["AWS_REGION"])
        content_blocks = [{"text": user_text}]
        if clean_b64:
            content_blocks.append({
                "image": {
                    "format": "png",
                    "source": {"bytes": base64.b64decode(clean_b64)}
                }
            })

        response = bedrock.converse(
            modelId=CFG["BEDROCK_MODEL_ID"],
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": content_blocks}],
            inferenceConfig={"temperature": 0.2, "maxTokens": 800}
        )
        raw_reply = response["output"]["message"]["content"][0]["text"]
    else:
        # Use moondream (1.7GB) for images, llama3.2:1b (1.3GB) for fast text + JSON
        model_to_use = CFG["OLLAMA_VISION_MODEL"] if clean_b64 else os.getenv("OLLAMA_TEXT_MODEL", "llama3.2:1b")
        ollama_msg = {"role": "user", "content": user_text}
        if clean_b64:
            ollama_msg["images"] = [clean_b64]

        res = requests.post(
            f"{CFG['OLLAMA_URL']}/api/chat",
            json={
                "model": model_to_use,
                "messages": [{"role": "system", "content": system_prompt}, ollama_msg],
                "format": "json",
                "stream": False
            },
            timeout=120
        )
        res.raise_for_status()
        raw_reply = res.json()["message"]["content"]

    cleaned = raw_reply.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return json.loads(cleaned.strip())


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS doctors (
                id SERIAL PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                specialty VARCHAR(100) NOT NULL,
                department VARCHAR(100) NOT NULL,
                available_days VARCHAR(100) NOT NULL,
                consultation_fee DECIMAL(10, 2) NOT NULL
            );
            CREATE TABLE IF NOT EXISTS appointments (
                id SERIAL PRIMARY KEY,
                patient_name VARCHAR(100) NOT NULL,
                patient_phone VARCHAR(20) NOT NULL,
                doctor_id INTEGER REFERENCES doctors(id),
                appointment_date DATE NOT NULL,
                time_slot VARCHAR(20) NOT NULL,
                status VARCHAR(20) DEFAULT 'CONFIRMED',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(doctor_id, appointment_date, time_slot)
            );
            CREATE TABLE IF NOT EXISTS audit_logs (
                id SERIAL PRIMARY KEY,
                action VARCHAR(100) NOT NULL,
                details TEXT,
                logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS medical_knowledge (
                id SERIAL PRIMARY KEY,
                specialty VARCHAR(100) NOT NULL,
                content TEXT NOT NULL,
                embedding vector(1024)
            );
        """)

        cur.execute("SELECT COUNT(*) FROM doctors;")
        if cur.fetchone()[0] == 0:
            cur.execute("""
                INSERT INTO doctors (name, specialty, department, available_days, consultation_fee)
                VALUES 
                    ('Dr. Ananya Sharma', 'Cardiologist', 'Heart & Vascular Institute', 'Mon, Wed, Fri', 150.00),
                    ('Dr. Rajesh Verma', 'Orthopedic Surgeon', 'Bone & Joint Center', 'Tue, Thu, Sat', 120.00),
                    ('Dr. Priya Nair', 'Neurologist', 'Neurosciences', 'Mon - Fri', 180.00),
                    ('Dr. Vikram Rao', 'General Physician', 'Internal Medicine', 'Daily', 80.00);
            """)

        cur.execute("SELECT COUNT(*) FROM medical_knowledge;")
        if cur.fetchone()[0] == 0:
            dataset = load_medical_dataset()
            for item in dataset:
                try:
                    emb = get_embedding(item["content"])
                    cur.execute(
                        "INSERT INTO medical_knowledge (specialty, content, embedding) VALUES (%s, %s, %s);",
                        (item["specialty"], item["content"], str(emb))
                    )
                except Exception as e:
                    print(f"Embedding skipped for item: {e}")

        conn.commit()
        print(f"Database & pgvector initialized (AI={CFG['AI_PROVIDER']}, DATASET={CFG['DATASET_SOURCE']}).")
    finally:
        cur.close()
        conn.close()

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="CityCare Hospital Production AI API", version=CFG["APP_VERSION"], lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class AppointmentCreate(BaseModel):
    patient_name: str
    patient_phone: str
    doctor_id: int
    appointment_date: date
    time_slot: str

class ChatRequest(BaseModel):
    message: str
    image_base64: str | None = None

@app.get("/api/health")
def health():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1;")
    cur.close()
    conn.close()
    return {"status": "UP", "version": CFG["APP_VERSION"], "ai_provider": CFG["AI_PROVIDER"]}

@app.get("/api/doctors")
def get_doctors():
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cur.execute("SELECT * FROM doctors ORDER BY id ASC;")
        return {"version": f"{CFG['APP_VERSION']} ({CFG['AI_PROVIDER'].upper()})", "doctors": cur.fetchall()}
    finally:
        cur.close()
        conn.close()

@app.get("/api/appointments")
def get_appointments():
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cur.execute("""
            SELECT a.id, a.patient_name, a.patient_phone, a.appointment_date, a.time_slot, a.status,
                   d.name AS doctor_name, d.specialty
            FROM appointments a JOIN doctors d ON a.doctor_id = d.id
            ORDER BY a.appointment_date DESC, a.id DESC;
        """)
        return cur.fetchall()
    finally:
        cur.close()
        conn.close()

@app.post("/api/appointments", status_code=201)
def create_appointment(booking: AppointmentCreate):
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cur.execute(
            """
            INSERT INTO appointments (patient_name, patient_phone, doctor_id, appointment_date, time_slot)
            VALUES (%s, %s, %s, %s, %s) RETURNING *;
            """,
            (booking.patient_name, booking.patient_phone, booking.doctor_id, booking.appointment_date, booking.time_slot)
        )
        new_app = cur.fetchone()
        cur.execute(
            "INSERT INTO audit_logs (action, details) VALUES (%s, %s);",
            ("APPOINTMENT_BOOKED", f"{booking.patient_name} booked Doctor ID {booking.doctor_id} on {booking.appointment_date}")
        )
        conn.commit()
        return {"message": "Appointment confirmed", "appointment": new_app}
    except psycopg2.IntegrityError:
        conn.rollback()
        raise HTTPException(status_code=409, detail="This time slot is already booked.")
    finally:
        cur.close()
        conn.close()

@app.post("/api/chat")
def ai_healthcare_chat(req: ChatRequest):
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        rag_context = ""
        try:
            q_emb = get_embedding(req.message or "medical symptom or uploaded image evaluation")
            cur.execute(
                "SELECT specialty, content FROM medical_knowledge ORDER BY embedding <-> %s::vector LIMIT 2;",
                (str(q_emb),)
            )
            rag_context = "\n".join([f"- [{r['specialty']}]: {r['content']}" for r in cur.fetchall()])
        except Exception as e:
            print(f"Vector search skipped: {e}")

        cur.execute("SELECT id, name, specialty, department, available_days, consultation_fee FROM doctors;")
        doctors_text = "\n".join([
            f"- ID {d['id']}: {d['name']} ({d['specialty']}, {d['department']}) | Days: {d['available_days']} | Fee: ${d['consultation_fee']}"
            for d in cur.fetchall()
        ])

        system_prompt = f"""You are the CityCare Hospital AI Assistant.
Rules:
1. If a patient describes symptoms or shares an image, explain general educational possibilities clearly, highlight urgent warning signs requiring immediate medical attention, and recommend the best matching doctor from the Hospital Doctors list. Never give a definitive medical diagnosis.
2. If the user asks to view appointments or wants to book an appointment, set "show_appointment_table": true.
3. If the user provides ALL 5 required booking details (patient_name, patient_phone, doctor_id, appointment_date as YYYY-MM-DD, and time_slot), include a "booking_action" object. Otherwise keep "booking_action": null and ask for the missing details.

Hospital Doctors:
{doctors_text}

Medical Triage Knowledge:
{rag_context}

Return ONLY valid JSON with these exact keys:
{{
  "reply": "Your clear, helpful response",
  "show_appointment_table": true or false,
  "booking_action": null or {{"patient_name": "...", "patient_phone": "...", "doctor_id": 1, "appointment_date": "2026-12-30", "time_slot": "10:00 AM"}}
}}"""

        user_prompt = req.message or "Please inspect this uploaded medical image, explain general possibilities, and suggest the right specialist at CityCare."
        ai_res = invoke_vision_llm(system_prompt, user_prompt, req.image_base64)

        booking_confirmed = False
        if ai_res.get("booking_action"):
            b = ai_res["booking_action"]
            try:
                cur.execute(
                    """
                    INSERT INTO appointments (patient_name, patient_phone, doctor_id, appointment_date, time_slot)
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    (b["patient_name"], b["patient_phone"], int(b["doctor_id"]), b["appointment_date"], b["time_slot"])
                )
                cur.execute(
                    "INSERT INTO audit_logs (action, details) VALUES (%s, %s);",
                    ("AI_CHAT_BOOKING", f"AI booked {b['patient_name']} with Doctor ID {b['doctor_id']}")
                )
                conn.commit()
                booking_confirmed = True
                ai_res["show_appointment_table"] = True
                ai_res["reply"] += "\n\nAppointment confirmed! I have opened and updated the schedule table below."
            except psycopg2.IntegrityError:
                conn.rollback()
                ai_res["reply"] += "\n\nThat slot is already taken. Please pick another time from the table below."
            except Exception as book_err:
                conn.rollback()
                ai_res["reply"] += f"\n\nBooking error: {str(book_err)}"

        return {
            "reply": ai_res.get("reply", ""),
            "show_appointment_table": bool(ai_res.get("show_appointment_table", False)),
            "booking_confirmed": booking_confirmed
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cur.close()
        conn.close()
