"""
Neo4j -> prompt -> HuggingFace LLM pipeline (Qwen or Llama)
Usage:
  1. Set environment variables or edit the NEO4J_* and HF_TOKEN values below.
  2. Install required packages:
     pip install neo4j transformers accelerate bitsandbytes sentencepiece safetensors
     bitsandbytes only required for quantized/ 4-bit path
  3. Run.

Notes:
 - If you have limited GPU memory, use the quantize=True option (requires bitsandbytes).
 - If using Hugging Face gated models (Llama 3 family, some Qwen), ensure HF_TOKEN has access.
"""

import re, textwrap, torch
from neo4j import GraphDatabase

# --- (re)define fetch if not already present ---
def fetch_golden_from_neo4j(uri, user, password, query, database="neo4j"):
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database=database) as session:
            rec = session.run(query).single()
            if not rec:
                return None
            return {
                "CurrentFindingID": rec.get("CurrentFindingID"),
                "FindingText": rec.get("FindingText"),
                "JCIClauseID": rec.get("JCIClauseID"),
                "JCIClauseText": rec.get("JCIClauseText"),
                "SimilarSHCCClauseID": rec.get("SimilarSHCCClauseID"),
                "SimilarSHCCClauseText": rec.get("SimilarSHCCClauseText"),
                "PriorFindings": rec.get("PriorFindings") or []
            }
    finally:
        driver.close()

# --- Prompt builder: includes user question and formatted prior findings ---
def build_prompt_from_record(record, user_question):
    assert record, "record cannot be None"
    pf = record.get("PriorFindings") or []
    if pf:
        lines = []
        for i,p in enumerate(pf, start=1):
            pid = p.get("id") or "unknown"
            ptext = (p.get("text") or "").replace("\n"," ").strip()
            prem = (p.get("remediation") or "").replace("\n"," ").strip()
            pdate = p.get("audit_date") or ""
            lines.append(f"{i}) id:{pid} | date:{pdate} | finding: \"{ptext}\" | remediation: \"{prem}\"")
        prior_block = "\n".join(lines)
    else:
        prior_block = "No prior findings found."

    evidence = [
        f"CurrentFindingID: {record.get('CurrentFindingID','unknown')}",
        f"FindingText: \"{record.get('FindingText','')}\"",
        f"JCIClauseID: {record.get('JCIClauseID','unknown')}",
        f"JCIClauseText: \"{record.get('JCIClauseText','')}\"",
        f"SimilarSHCCClauseID: {record.get('SimilarSHCCClauseID') or 'none'}",
        f"SimilarSHCCClauseText: \"{record.get('SimilarSHCCClauseText') or ''}\"",
        "PriorFindings:",
        prior_block
    ]
    evidence_block = "\n".join(evidence)

    prompt = f"""
User question:
{user_question}

Evidence (VERBATIM from KG; do NOT invent facts):
{evidence_block}

Task:
Answer the user question using ONLY the evidence above. Cite IDs from the evidence if relevant. If something is missing, write "unknown". Provide a short explanation (2-5 sentences) and up to 3 concise optional remediation steps (reuse prior remediation text if applicable).
"""
    return prompt.strip()

# --- Robust generation: ensure room, generate, slice continuation, quick ID-check ---
def generate_with_model_and_check(tokenizer, model, prompt, max_new_tokens=300, temperature=0.0, evidence_ids=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # tokenize (no truncation first)
    enc = tokenizer(prompt, return_tensors="pt", truncation=False)
    input_ids = enc["input_ids"]
    input_len = input_ids.shape[1]
    model_max = getattr(tokenizer, "model_max_length", 2048)

    # truncate prompt if not enough room
    if input_len + max_new_tokens > model_max:
        allowed = max(1, model_max - max_new_tokens)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=allowed)
        input_ids = enc["input_ids"]
        input_len = input_ids.shape[1]
        print(f"[debug] prompt truncated to {input_len} tokens to allow {max_new_tokens} new tokens.")

    enc = {k: v.to(device) for k,v in enc.items()}

    # generate
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature>0.0),
            temperature=temperature,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id)
        )

    out_ids = out[0]                # tensor of length input_len + gen_len
    total_len = out_ids.shape[0]
    if total_len <= input_len:
        print("[debug] model produced no continuation tokens")
        return ""

    # slice continuation and decode
    cont_ids = out_ids[input_len:].cpu()
    generated = tokenizer.decode(cont_ids, skip_special_tokens=True).strip()

    # simple ID hallucination check (clause-like tokens)
    if evidence_ids:
        found = set(re.findall(r"\b[A-Z]{1,6}\.?\d+(?:\.\d+)*\b|\bR_[A-Z0-9_]+\b", generated))
        evidence_set = {str(x) for x in evidence_ids if x}
        suspicious = {x for x in found if len(x) > 2 and x not in evidence_set}
        if suspicious:
            print("[warning] Generated text contains potential IDs not present in evidence:", suspicious)

    return generated

# -------------------------
# --- EXECUTION (single cell)
# -------------------------
# 1) set user question
user_q = "What specific finding text was recorded for Clause IPSG.3, and what prior remediation was suggested for a similar high-alert medication finding in any past audit?"

# 2) fetch record (uses your GOLDEN_QUERY & neo4j config variables)
record = fetch_golden_from_neo4j(NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, GOLDEN_QUERY)
if not record:
    raise SystemExit("No golden record found — ensure the graph and query are correct.")

print("Fetched evidence keys:", list(record.keys()))
print("Sample finding text:", record.get("FindingText","")[:200])

# 3) build prompt (includes user question)
prompt = build_prompt_from_record(record, user_q)
print("\n--- Prompt preview (truncated) ---\n")
print(prompt[:1200], "...")   # preview only so notebook output stays tidy

# 4) load model/tokenizer (reuse your loader)
tokenizer, model = load_model_and_tokenizer(MODEL_CHOICE, quantize_4bit=QUANTIZE_4BIT)
print("Model loaded.")

# 5) prepare evidence ids for post-check
evidence_ids = [
    record.get("CurrentFindingID"),
    record.get("JCIClauseID"),
    record.get("SimilarSHCCClauseID")
] + [p.get("id") for p in (record.get("PriorFindings") or []) if p.get("id")]

# 6) generate and print only the model's answer (continuation)
answer = generate_with_model_and_check(tokenizer, model, prompt, max_new_tokens=300, temperature=0.0, evidence_ids=evidence_ids)
print("\n=== Model Answer ===\n")
print(answer)
