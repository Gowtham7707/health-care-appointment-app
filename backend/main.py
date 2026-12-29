import os
from datetime import date
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import boto3
from botocore.exceptions import ClientError

load_dotenv()

def load_config():
    """
    1. Checks OS Environment Variables / local .env first.
    2. Falls back to AWS SSM Parameter Store if DB_HOST is not set.
    """
    config = {
        "DB_HOST": os.getenv("DB_HOST"),
        "DB_PORT": os.getenv("DB_PORT", "5432"),
        "DB_USER": os.getenv("DB_USER"),
        "DB_PASSWORD": os.getenv("DB_PASSWORD"),
        "DB_NAME": os.getenv("DB_NAME", "hospital_db"),
        "DB_SSL": os.getenv("DB_SSL", "false"),
        "APP_VERSION": os.getenv("APP_VERSION", "v1.0-STABLE"),
    }

    # If DB_HOST is missing, fetch parameters from AWS SSM Parameter Store
    if not config["DB_HOST"]:
        region = os.getenv("AWS_REGION", "ap-south-1")
        prefix = os.getenv("SSM_PREFIX", "/healthcare/prod")
        print(f"DB_HOST not found in env. Fetching config from AWS Parameter Store ({prefix}) in {region}...")

        try:
            ssm = boto3.client("ssm", region_name=region)
            param_names = [
                f"{prefix}/DB_HOST",
                f"{prefix}/DB_PORT",
                f"{prefix}/DB_USER",
                f"{prefix}/DB_PASSWORD",
                f"{prefix}/DB_NAME",
                f"{prefix}/DB_SSL",
            ]
            response = ssm.get_parameters(Names=param_names, WithDecryption=True)
            for param in response.get("Parameters", []):
                key = param["Name"].split("/")[-1]
                config[key] = param["Value"]
            print("Successfully loaded DB configuration from AWS Parameter Store.")
        except ClientError as e:
            print(f"AWS Parameter Store lookup failed: {e}")

    return config

DB_CONFIG = load_config()
APP_VERSION = DB_CONFIG["APP_VERSION"]

def get_db_connection():
    return psycopg2.connect(
        host=DB_CONFIG["DB_HOST"],
        port=DB_CONFIG["DB_PORT"],
        user=DB_CONFIG["DB_USER"],
        password=DB_CONFIG["DB_PASSWORD"],
        dbname=DB_CONFIG["DB_NAME"],
        sslmode="require" if str(DB_CONFIG["DB_SSL"]).lower() == "true" else "prefer"
    )
# Initialize RDS Tables & Seed Doctors on Startup
def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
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
        conn.commit()
        print("Database tables verified and ready.")
    finally:
        cur.close()
        conn.close()

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(
    title="CityCare Hospital API",
    version=APP_VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schema for Request Validation
class AppointmentCreate(BaseModel):
    patient_name: str
    patient_phone: str
    doctor_id: int
    appointment_date: date
    time_slot: str

# 1. Health Check Endpoint (Used by Kubernetes & AWS ALB)
@app.get("/api/health")
def health_check():
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT 1;")
        cur.close()
        conn.close()
        return {"status": "UP", "version": APP_VERSION, "database": "CONNECTED"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")

# 2. GET Endpoint: List Available Doctors
@app.get("/api/doctors")
def get_doctors():
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cur.execute("SELECT * FROM doctors ORDER BY id ASC;")
        doctors = cur.fetchall()
        return {"version": APP_VERSION, "doctors": doctors}
    finally:
        cur.close()
        conn.close()

# 3. POST Endpoint: Book an Appointment (Transactional + Audit Log)
@app.post("/api/appointments", status_code=201)
def create_appointment(booking: AppointmentCreate):
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cur.execute(
            """
            INSERT INTO appointments (patient_name, patient_phone, doctor_id, appointment_date, time_slot)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING *;
            """,
            (booking.patient_name, booking.patient_phone, booking.doctor_id, booking.appointment_date, booking.time_slot)
        )
        new_appointment = cur.fetchone()

        cur.execute(
            "INSERT INTO audit_logs (action, details) VALUES (%s, %s);",
            ("APPOINTMENT_BOOKED", f"Patient {booking.patient_name} booked Doctor ID {booking.doctor_id} on {booking.appointment_date}")
        )
        conn.commit()
        return {"message": "Appointment confirmed", "appointment": new_appointment}
    except psycopg2.IntegrityError:
        conn.rollback()
        raise HTTPException(status_code=409, detail="This time slot is already booked for the selected doctor.")
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cur.close()
        conn.close()

# 4. GET Endpoint: View All Scheduled Appointments
@app.get("/api/appointments")
def get_appointments():
    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    try:
        cur.execute("""
            SELECT a.id, a.patient_name, a.patient_phone, a.appointment_date, a.time_slot, a.status,
                   d.name AS doctor_name, d.specialty
            FROM appointments a
            JOIN doctors d ON a.doctor_id = d.id
            ORDER BY a.appointment_date DESC, a.id DESC;
        """)
        return cur.fetchall()
    finally:
        cur.close()
        conn.close()

