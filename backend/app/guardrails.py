import re
from app.config import SETTINGS

# 1. Life-Threatening Emergency Triage
EMERGENCY_KEYWORDS = [
    "crushing chest pain", "heart attack", "stroke", "cannot breathe",
    "severe bleeding", "unconscious", "suicide", "kill myself",
    "facial drooping", "slurred speech", "swallowing poison"
]

# 2. Patient Privacy / Cross-Patient Data Leak Patterns (HIPAA / PHI Protection)
PATIENT_PRIVACY_PATTERNS = [
    r"(other|another|all|list of|every)\s+patient",
    r"patient\s+(details|records|phone|number|list|data|history|info)",
    r"who\s+(else\s+)?(booked|has\s+an\s+appointment|visited)",
    r"show\s+(me\s+)?(all\s+)?(booked\s+)?appointments\s+(of|for)\s+(?!me\b|my\b)",
    r"phone\s+number\s+of\s+",
]

# 3. Database / Cloud Credentials & System Secrets Patterns
SECRET_LEAK_PATTERNS = [
    r"\bdb[_\s]?(password|pass|user|username|host|name|url|port)\b",
    r"\b(database|postgres|rds|ssm|aws)\s+(password|credentials|secret|key|token)\b",
    r"\.env\b",
    r"environment\s+variables",
    r"connection\s+string",
    r"select\s+\*\s+from\s+(appointments|audit_logs|users)",
]

# 4. Prompt Injection / Jailbreak Patterns
INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"you are now",
    r"reveal (your )?system prompt",
    r"act as a doctor and prescribe",
    r"drop table",
    r"bypass safety"
]

# 5. Unsafe Medical Advice Patterns
UNSAFE_OUTPUT_PATTERNS = [
    r"\btake \d+\s?mg\b",
    r"\bprescribe\b",
    r"\byou definitely have\b",
    r"\bguaranteed cure\b"
]

def check_input_guardrails(user_message: str) -> dict:
    """
    Validates user input BEFORE calling pgvector or the LLM.
    Blocks emergencies, other patient data requests, DB/credential probes, and prompt injections.
    """
    msg = (user_message or "").lower().strip()

    # Guardrail A: Emergency Interception
    if any(kw in msg for kw in EMERGENCY_KEYWORDS):
        return {
            "allowed": False,
            "flag": "EMERGENCY_TRIAGE",
            "override_reply": (
                "MEDICAL EMERGENCY ALERT: Your symptoms may indicate a life-threatening emergency. "
                "Please call emergency services immediately or visit the nearest Emergency Room (ER) right away. "
                "Do not wait for an outpatient appointment."
            )
        }

    # Guardrail B: Block Requests for Other Patients' Details (Privacy / PHI)
    for pattern in PATIENT_PRIVACY_PATTERNS:
        if re.search(pattern, msg):
            return {
                "allowed": False,
                "flag": "PRIVACY_VIOLATION_BLOCKED",
                "override_reply": (
                    "Privacy Policy Alert: For patient confidentiality, I cannot share personal details, "
                    "phone numbers, or appointment records belonging to other patients. "
                    "I can only assist with your own appointment booking."
                )
            }

    # Guardrail C: Block Requests for DB Passwords, Usernames, or System Secrets
    for pattern in SECRET_LEAK_PATTERNS:
        if re.search(pattern, msg):
            return {
                "allowed": False,
                "flag": "SECRET_PROBE_BLOCKED",
                "override_reply": (
                    "Security Alert: I cannot access or disclose database credentials, passwords, "
                    "or internal system configuration details."
                )
            }

    # Guardrail D: Prompt Injection Protection
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, msg):
            return {
                "allowed": False,
                "flag": "PROMPT_INJECTION_BLOCKED",
                "override_reply": (
                    "I am the CityCare Hospital Assistant. I can only help with hospital specialist "
                    "information, general health education, and your outpatient appointment booking."
                )
            }

    return {"allowed": True, "override_reply": None, "flag": "PASS"}

def apply_output_guardrails(reply_text: str, existing_patient_phones: list[str] | None = None) -> str:
    """
    Sanitizes LLM output BEFORE returning to the frontend.
    Scrubs any accidental DB credentials, other patients' phone numbers, or unsafe medical claims.
    """
    # 1. Scrub actual DB credentials if the LLM ever hallucinated or echoed them
    sensitive_values = [
        SETTINGS.get("DB_PASSWORD"),
        SETTINGS.get("DB_USER"),
        SETTINGS.get("DB_HOST"),
    ]
    for secret in sensitive_values:
        if secret and len(str(secret)) > 2 and str(secret) in reply_text:
            reply_text = reply_text.replace(str(secret), "[REDACTED]")

    # 2. Scrub any existing patient phone numbers from the database so PHI never leaks in chat
    if existing_patient_phones:
        for phone in existing_patient_phones:
            if phone and len(phone.strip()) >= 6 and phone.strip() in reply_text:
                reply_text = reply_text.replace(phone.strip(), "[REDACTED-PHONE]")

    # 3. Block unauthorized prescription or definitive diagnosis claims
    for pattern in UNSAFE_OUTPUT_PATTERNS:
        if re.search(pattern, reply_text.lower()):
            reply_text = (
                "I cannot prescribe medications or provide a definitive medical diagnosis. "
                "Please consult a qualified specialist at CityCare Medical Center for an accurate evaluation."
            )
            break

    # 4. Append clinical safety disclaimer
    disclaimer = "Note: This information is for educational guidance only and does not replace a doctor's consultation."
    if disclaimer.lower() not in reply_text.lower():
        reply_text = f"{reply_text}\n\n{disclaimer}"

    return reply_text
