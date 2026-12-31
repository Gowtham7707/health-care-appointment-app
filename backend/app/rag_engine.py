import json
import base64
import requests
import boto3
from app.config import SETTINGS

_local_reranker = None

def get_local_reranker():
    global _local_reranker
    if _local_reranker is None:
        from sentence_transformers import CrossEncoder
        _local_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _local_reranker

def normalize_vector(vec: list[float], target_dim: int = 1024) -> list[float]:
    return vec[:target_dim] if len(vec) >= target_dim else vec + [0.0] * (target_dim - len(vec))

def get_embedding(text: str) -> list[float]:
    """Generates 1024-d embeddings via AWS Bedrock Titan V2 or Local Ollama."""
    if SETTINGS["AI_PROVIDER"].lower() == "aws":
        bedrock = boto3.client("bedrock-runtime", region_name=SETTINGS["AWS_REGION"])
        body = json.dumps({"inputText": text, "dimensions": 1024, "normalize": True})
        res = bedrock.invoke_model(modelId=SETTINGS["BEDROCK_EMBED_MODEL_ID"], body=body)
        return normalize_vector(json.loads(res["body"].read())["embedding"], 1024)

    res = requests.post(
        f"{SETTINGS['OLLAMA_URL']}/api/embeddings",
        json={"model": SETTINGS["OLLAMA_EMBED_MODEL"], "prompt": text},
        timeout=30
    )
    res.raise_for_status()
    return normalize_vector(res.json()["embedding"], 1024)

def retrieve_and_rerank(cur, query_text: str) -> list[dict]:
    """
    Stage 1: Hybrid Search (HNSW halfvec Cosine Similarity + PostgreSQL Full-Text Keyword Search via RRF).
    Stage 2: Cross-Encoder (Local) or Bedrock Rerank (AWS) to pick top RERANK_TOP_N chunks.
    """
    q_emb = get_embedding(query_text)
    vec_str = str(q_emb)
    top_k = SETTINGS["TOP_K"]
    threshold = SETTINGS["SIMILARITY_THRESHOLD"]

    # Hybrid Search combining HNSW halfvec Vector Rank + GIN Keyword Rank (RRF)
    cur.execute(
        """
        WITH vector_matches AS (
            SELECT id, specialty, content,
                   1 - (embedding <=> %s::halfvec) AS vec_score,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s::halfvec) AS vec_rank
            FROM medical_knowledge
            WHERE 1 - (embedding <=> %s::halfvec) >= %s
            LIMIT %s
        ),
        keyword_matches AS (
            SELECT id, specialty, content,
                   ts_rank_cd(search_tsv, plainto_tsquery('english', %s)) AS kw_score,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, plainto_tsquery('english', %s)) DESC) AS kw_rank
            FROM medical_knowledge
            WHERE search_tsv @@ plainto_tsquery('english', %s)
            LIMIT %s
        )
        SELECT
            COALESCE(v.specialty, k.specialty) AS specialty,
            COALESCE(v.content, k.content) AS content,
            (COALESCE(1.0 / (60 + v.vec_rank), 0.0) + COALESCE(1.0 / (60 + k.kw_rank), 0.0)) AS hybrid_rrf_score
        FROM vector_matches v
        FULL OUTER JOIN keyword_matches k ON v.id = k.id
        ORDER BY hybrid_rrf_score DESC
        LIMIT %s;
        """,
        (vec_str, vec_str, vec_str, threshold, top_k, query_text, query_text, query_text, top_k, top_k)
    )
    candidates = cur.fetchall()
    if not candidates:
        return []

    final_n = SETTINGS["RERANK_TOP_N"]

    if SETTINGS["AI_PROVIDER"].lower() == "aws":
        try:
            agent_rt = boto3.client("bedrock-agent-runtime", region_name=SETTINGS["AWS_REGION"])
            resp = agent_rt.rerank(
                queries=[{"type": "TEXT", "textQuery": {"text": query_text}}],
                sources=[
                    {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": c["content"]}}}
                    for c in candidates
                ],
                rerankingConfiguration={
                    "type": "BEDROCK_RERANKING_MODEL",
                    "bedrockRerankingConfiguration": {
                        "numberOfResults": final_n,
                        "modelConfiguration": {
                            "modelArn": f"arn:aws:bedrock:{SETTINGS['AWS_REGION']}::foundation-model/amazon.rerank-v1:0"
                        }
                    }
                }
            )
            return [candidates[r["index"]] for r in resp.get("results", [])]
        except Exception as e:
            print(f"Bedrock rerank fallback to hybrid order: {e}")
            return candidates[:final_n]
    else:
        reranker = get_local_reranker()
        pairs = [[query_text, c["content"]] for c in candidates]
        scores = reranker.predict(pairs)
        scored = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:final_n]]
def generate_rag_response(system_prompt: str, user_text: str, image_base64: str | None = None) -> dict:
    """Calls AWS Bedrock Converse API or Local Ollama Vision/Text with configured TEMPERATURE & MAX_TOKENS."""
    clean_b64 = image_base64.split(",")[-1] if image_base64 else None

    if SETTINGS["AI_PROVIDER"].lower() == "aws":
        bedrock = boto3.client("bedrock-runtime", region_name=SETTINGS["AWS_REGION"])
        content_blocks = [{"text": user_text}]
        if clean_b64:
            content_blocks.append({
                "image": {"format": "png", "source": {"bytes": base64.b64decode(clean_b64)}}
            })

        response = bedrock.converse(
            modelId=SETTINGS["BEDROCK_MODEL_ID"],
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": content_blocks}],
            inferenceConfig={
                "temperature": SETTINGS["TEMPERATURE"],
                "maxTokens": SETTINGS["MAX_TOKENS"]
            }
        )
        raw_reply = response["output"]["message"]["content"][0]["text"]
    else:
        model_to_use = SETTINGS["OLLAMA_VISION_MODEL"] if clean_b64 else SETTINGS["OLLAMA_TEXT_MODEL"]
        ollama_msg = {"role": "user", "content": user_text}
        if clean_b64:
            ollama_msg["images"] = [clean_b64]

        res = requests.post(
            f"{SETTINGS['OLLAMA_URL']}/api/chat",
            json={
                "model": model_to_use,
                "messages": [{"role": "system", "content": system_prompt}, ollama_msg],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": SETTINGS["TEMPERATURE"],
                    "num_predict": SETTINGS["MAX_TOKENS"]
                }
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
