
import os
import json
import re
import time
import requests
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from rag import retrieve_evidence

# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL",
    "https://api.groq.com/openai/v1"
).rstrip("/")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

MAX_TOKENS = 450


# ============================================================
# 2. GROQ API CONNECTION
# ============================================================

def call_ai(messages, max_tokens=MAX_TOKENS):
    """
    Call Groq without leaving the Flask request sleeping for several minutes.
    Retry only when Groq explicitly indicates that the quota window will reset
    very soon. Never shorten a server-provided Retry-After value.
    """
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY missing in .env. Please configure your Groq API key."
        )

    url = f"{GROQ_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": "low"
    }

    # One short retry at most. Long TPM windows fail immediately with a
    # readable message rather than blocking the website for 90+ seconds.
    max_attempts = 2

    for attempt in range(max_attempts):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_time = None

                if retry_after:
                    try:
                        wait_time = float(retry_after)
                    except (TypeError, ValueError):
                        wait_time = None

                if wait_time is None:
                    patterns = [
                        r"try again in\\s*([0-9.]+)\\s*s",
                        r"retry after\\s*([0-9.]+)\\s*s",
                        r"try again in\\s*([0-9.]+)\\s*seconds?"
                    ]
                    for pattern in patterns:
                        match = re.search(
                            pattern, response.text, re.IGNORECASE
                        )
                        if match:
                            wait_time = float(match.group(1))
                            break

                # If Groq has not supplied a reset time, do not guess that
                # a short sleep will help. A TPM window may still be active.
                if wait_time is None:
                    raise RuntimeError(
                        "Groq rate limit reached (HTTP 429). "
                        "No reset time was supplied. Please wait for the "
                        "Groq quota window to reset, then try again."
                    )

                # Only retry if the provider says the reset is imminent.
                if wait_time > 8 or attempt == max_attempts - 1:
                    raise RuntimeError(
                        f"Groq token-per-minute limit reached. "
                        f"Groq asks you to wait about {wait_time:.0f} seconds. "
                        "The chatbot stopped instead of keeping the request "
                        "waiting. Please wait for the quota window to reset "
                        "before submitting another question."
                    )

                print(
                    f"[GROQ RATE LIMIT] Short retry in {wait_time:.1f} seconds..."
                )
                time.sleep(max(1, wait_time))
                continue

            if response.status_code != 200:
                raise RuntimeError(
                    f"Groq API error {response.status_code}: {response.text[:1000]}"
                )

            result = response.json()
            choices = result.get("choices") or []
            if not choices:
                raise RuntimeError(
                    "Groq returned no choices. "
                    f"Response: {str(result)[:1000]}"
                )

            choice = choices[0]
            message = choice.get("message") or {}
            content = message.get("content")

            if isinstance(content, list):
                content = "".join(
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict)
                )

            if isinstance(content, str) and content.strip():
                return content.strip()

            finish_reason = choice.get("finish_reason")
            usage = result.get("usage", {})
            reasoning = message.get("reasoning")
            reasoning_length = len(reasoning) if isinstance(reasoning, str) else 0

            print(
                "[GROQ EMPTY CONTENT] "
                f"finish_reason={finish_reason}; usage={usage}; "
                f"reasoning_chars={reasoning_length}"
            )
            raise RuntimeError(
                "Groq returned an empty final answer. "
                "Check the finish_reason and token usage printed above."
            )

        except requests.exceptions.Timeout:
            raise RuntimeError("Groq API request timed out. Please try again.")
        except requests.exceptions.RequestException as error:
            raise RuntimeError(f"Groq connection failed: {error}")

    raise RuntimeError("Groq API request failed.")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def parse_json(text):

    if isinstance(text, dict):
        return text

    if isinstance(text, list):
        return {"items": text}

    text = str(text).strip()

    # Remove Markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find JSON object inside additional text
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    return {"result": text}


def get_text(item):

    if isinstance(item, str):
        return item.strip()

    if isinstance(item, dict):

        for key in (
            "content",
            "text",
            "page_content",
            "snippet",
            "description"
        ):
            value = item.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        return json.dumps(item, ensure_ascii=False)

    return str(item)


def normalize_sources(data):

    sources = []

    def collect(item):

        if item is None:
            return

        if isinstance(item, str):
            if item.strip():
                sources.append({
                    "source": "Retrieved evidence",
                    "content": item.strip()
                })
            return

        if isinstance(item, list):
            for value in item:
                collect(value)
            return

        if isinstance(item, dict):

            # A single evidence item
            content = None

            for key in (
                "content",
                "text",
                "page_content",
                "snippet"
            ):
                if isinstance(item.get(key), str):
                    content = item[key]
                    break

            if content:
                metadata = item.get("metadata", {})

                if not isinstance(metadata, dict):
                    metadata = {}

                source_name = (
                    item.get("source")
                    or item.get("title")
                    or metadata.get("source")
                    or metadata.get("title")
                    or "Retrieved evidence"
                )

                source_url = (
                    item.get("url")
                    or metadata.get("url")
                    or ""
                )

                sources.append({
                    "source": str(source_name),
                    "url": str(source_url),
                    "content": content.strip()
                })

                return

            # Handle grouped retrieval results
            for value in item.values():
                if isinstance(value, (dict, list)):
                    collect(value)

    collect(data)

    # Remove duplicate evidence
    unique = []
    seen = set()

    for source in sources:

        key = (
            source["source"],
            source["content"][:300]
        )

        if key not in seen:
            seen.add(key)
            unique.append(source)

    return unique


def evidence_text(sources, max_sources=3, max_chars_per_source=650):
    """Build compact evidence context to reduce Groq token-per-minute usage."""
    if not sources:
        return "No supporting evidence was retrieved."

    output = []
    for index, source in enumerate(sources[:max_sources], start=1):
        content = str(source.get("content", ""))[:max_chars_per_source]
        output.append(
            f"SOURCE {index}\\n"
            f"Name: {source.get('source', 'Unknown')}\\n"
            f"URL: {source.get('url', 'Not provided')}\\n"
            f"Content: {content}"
        )
    return "\\n\\n".join(output)



def safe_list(value):

    if isinstance(value, list):
        return value

    if value is None:
        return []

    return [value]


# ============================================================
# SOURCE RELEVANCE HELPERS
# ============================================================

_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "who", "what",
    "when", "where", "why", "how", "which", "of", "in", "on", "at",
    "to", "for", "and", "or", "with", "by", "from", "about", "tell",
    "me", "please", "current", "latest", "give", "explain"
}


def source_relevance_score(query, source):
    """Transparent lexical relevance estimate; not a truth or credibility score."""
    query_terms = {
        token.lower() for token in re.findall(r"[a-zA-Z0-9]+", query)
        if len(token) > 1 and token.lower() not in _STOP_WORDS
    }
    if not query_terms:
        return 0.5

    text = " ".join([
        str(source.get("source", "")),
        str(source.get("content", ""))[:1200]
    ]).lower()
    text_terms = set(re.findall(r"[a-zA-Z0-9]+", text))
    overlap = len(query_terms & text_terms) / len(query_terms)

    search_score = source.get("score")
    try:
        search_score = float(search_score)
        # Tavily scores are normally 0..1. Clamp defensively.
        search_score = max(0.0, min(1.0, search_score))
        return round((0.75 * overlap) + (0.25 * search_score), 3)
    except (TypeError, ValueError):
        return round(overlap, 3)


# ============================================================
# 4. AGENT 1 - RETRIEVAL AGENT
# ============================================================

def agent_1_retrieval(query, document_ids=None):

    print("\n[AGENT 1] Retrieving evidence...")

    retrieved = retrieve_evidence(
        query,
        document_ids=document_ids,
        top_k=5,
        internet_results=5
    )

    sources = normalize_sources(retrieved)

    # Score relevance separately from source credibility.
    for source in sources:
        source["relevance_score"] = source_relevance_score(query, source)

    # Keep only minimally relevant sources. If every source scores poorly,
    # retain the best one but mark its weak relevance transparently.
    relevant_sources = [item for item in sources if item["relevance_score"] >= 0.12]
    if relevant_sources:
        sources = relevant_sources
    elif sources:
        sources = [max(sources, key=lambda item: item["relevance_score"])]
        sources[0]["relevance_warning"] = "Retrieved result has weak keyword relevance; verify carefully."

    sources.sort(key=lambda item: item.get("relevance_score", 0), reverse=True)

    print(f"[AGENT 1] Retrieved {len(sources)} relevant evidence items.")
    for index, source in enumerate(sources, 1):
        print(
            f"[SOURCE {index}] relevance={source.get('relevance_score')} | "
            f"{source.get('source')} | {source.get('url', '')}"
        )

    return {
        "query": query,
        "sources": sources,
        "evidence": evidence_text(sources)
    }


# ============================================================
# 5. AGENT 2 - ANSWER GENERATION AND CLAIM DECOMPOSITION
# ============================================================

def agent_2_generate_answer(query, evidence):

    print("\n[AGENT 2] Generating answer and extracting claims...")

    messages = [
        {
            "role": "system",
            "content": """
You are the Answer Generation and Claim Decomposition Agent.

Your responsibilities:

1. Understand the user's question.
2. Generate an answer using the supplied evidence.
3. Break the answer into individual factual claims.
4. Do not invent facts or sources.
5. Clearly identify information not supported by evidence.

Return valid JSON only, in this format:

{
    "draft_answer": "Your answer",
    "claims": [
        "Claim one",
        "Claim two"
    ],
    "unsupported_information": []
}
"""
        },
        {
            "role": "user",
            "content": f"""
USER QUESTION:
{query}

AVAILABLE EVIDENCE:
{evidence}

Generate the answer and decompose it into claims.
"""
        }
    ]

    result = parse_json(call_ai(messages, max_tokens=450))

    return {
        "draft_answer": result.get("draft_answer", result.get("result", "")),
        "claims": safe_list(result.get("claims", []))[:5],
        "unsupported_information": safe_list(
            result.get("unsupported_information", [])
        )
    }


# ============================================================
# 6. AGENT 3 - CLAIM VERIFICATION AGENT
# ============================================================

def agent_3_verify_claims(claims, evidence):

    print("\n[AGENT 3] Verifying individual claims...")

    if not claims:
        return {"verification": [], "overall_status": "insufficient_evidence"}

    messages = [
        {
            "role": "system",
            "content": """
You are the Claim Verification Agent. Verify EACH supplied claim only against
provided evidence. Do not infer support from a source merely mentioning the
same broad topic. A source must contain information that directly supports
or contradicts the claim.

Allowed statuses: supported, partially_supported, unsupported, contradicted.
Return JSON only with a verification array. Include exactly one item for
 each input claim, preserving the claim text. If evidence does not directly
 support a claim, use unsupported.

{"verification":[{"claim":"...","status":"supported","reason":"..."}],"overall_status":"partially_verified"}
"""
        },
        {
            "role": "user",
            "content": f"CLAIMS:\n{json.dumps(claims, ensure_ascii=False)}\n\nEVIDENCE:\n{evidence}\n\nVerify each claim independently."
        }
    ]

    raw = call_ai(messages, max_tokens=300)
    result = parse_json(raw)
    returned = safe_list(result.get("verification", []))

    allowed = {"supported", "partially_supported", "unsupported", "contradicted"}
    by_claim = {}
    for item in returned:
        if isinstance(item, dict):
            claim_text = str(item.get("claim", "")).strip().lower()
            if claim_text:
                by_claim[claim_text] = item

    normalized = []
    for claim in claims:
        claim_text = str(claim)
        item = by_claim.get(claim_text.strip().lower(), {})
        status = str(item.get("status", "unsupported")).lower().strip()
        if status not in allowed:
            status = "unsupported"
        normalized.append({
            "claim": claim_text,
            "status": status,
            "reason": str(item.get("reason") or "No matching verification result was returned; treated as unsupported.")
        })

    statuses = [item["status"] for item in normalized]
    if statuses and all(status == "supported" for status in statuses):
        overall = "fully_verified"
    elif any(status in ("supported", "partially_supported") for status in statuses):
        overall = "partially_verified"
    else:
        overall = "not_fully_verified"

    return {"verification": normalized, "overall_status": overall}


# ============================================================
# 7. AGENT 4 - SOURCE CREDIBILITY AGENT
# ============================================================

def agent_4_source_credibility(sources):

    print("\\n[AGENT 4] Assessing source credibility...")
    print(f"[AGENT 4] Sources received: {len(sources)}")

    if not sources:
        print("[AGENT 4 WARNING] No sources were passed to Agent 4.")
        return {
            "credibility": [],
            "overall_assessment": "No sources were retrieved, so credibility cannot be assessed."
        }

    # Send a compact source summary to Groq.
    source_information = []

    for index, source in enumerate(sources, start=1):
        source_information.append({
            "source_number": index,
            "name": source.get("source") or "Unknown",
            "url": source.get("url") or "",
            "content": (source.get("content") or "")[:350]
        })

    messages = [
        {
            "role": "system",
            "content": """
You are a source credibility assessment agent.

Assess only the information supplied for each source.
Use one rating: High, Medium, Low, or Unknown.

Do not claim to have checked domain authority, citation counts,
author credentials, or publication dates unless supplied.

Return valid JSON only:
{
  "credibility": [
    {
      "source_number": 1,
      "source_name": "Source name",
      "rating": "Unknown",
      "reason": "Explain what information is or is not available."
    }
  ],
  "overall_assessment": "Brief summary"
}
Include one result for every source number.
"""
        },
        {
            "role": "user",
            "content": json.dumps(source_information, ensure_ascii=False)
        }
    ]

    try:
        raw_response = call_ai(messages, max_tokens=250)
        print("[AGENT 4 RAW RESPONSE]", raw_response[:1500])

        result = parse_json(raw_response)
        credibility_results = safe_list(result.get("credibility", []))

        # Match returned assessments to the actual retrieved sources.
        by_number = {}
        for item in credibility_results:
            if isinstance(item, dict):
                try:
                    number = int(item.get("source_number"))
                    by_number[number] = item
                except (TypeError, ValueError):
                    continue

        final_results = []

        for index, source in enumerate(source_information, start=1):
            item = by_number.get(index, {})

            rating = str(item.get("rating", "Unknown")).title()
            if rating not in ("High", "Medium", "Low", "Unknown"):
                rating = "Unknown"

            final_results.append({
                "source_number": index,
                "source_name": item.get("source_name") or source["name"],
                "rating": rating,
                "reason": item.get(
                    "reason",
                    "The AI did not return a usable assessment for this source."
                )
            })

        return {
            "credibility": final_results,
            "overall_assessment": result.get(
                "overall_assessment",
                "Some source assessments were unavailable."
            )
        }

    except Exception as error:
        print(f"[AGENT 4 ERROR] {error}")

        # Preserve every source in the output without inventing a rating.
        fallback_results = []
        for index, source in enumerate(source_information, start=1):
            fallback_results.append({
                "source_number": index,
                "source_name": source["name"],
                "rating": "Unknown",
                "reason": "Credibility assessment failed. Please retry."
            })

        return {
            "credibility": fallback_results,
            "overall_assessment": "AI assessment failed; ratings are marked Unknown."
        }


# ============================================================
# 8. AGENT 5 - CONFLICT RESOLUTION AGENT
# ============================================================

def agent_5_resolve_conflicts(
    query,
    claims,
    verification,
    sources
):

    print("\n[AGENT 5] Resolving conflicting information...")

    messages = [
        {
            "role": "system",
            "content": """
You are the Conflict Resolution Agent.

Your responsibilities:

1. Identify contradictions between sources.
2. Identify claims with incomplete evidence.
3. Compare evidence carefully.
4. Do not invent a resolution when evidence is insufficient.
5. Explain unresolved disagreements.

Return valid JSON:

{
    "conflicts": [],
    "resolved_information": [],
    "unresolved_issues": [],
    "resolution_summary": "Summary"
}
"""
        },
        {
            "role": "user",
            "content": f"""
QUESTION:
{query}

CLAIMS:
{json.dumps(claims, ensure_ascii=False)}

VERIFICATION:
{json.dumps(verification, ensure_ascii=False)}

SOURCES:
{evidence_text(sources)}

Identify and resolve conflicts.
"""
        }
    ]

    result = parse_json(call_ai(messages, max_tokens=300))

    return {
        "conflicts": safe_list(result.get("conflicts", [])),
        "resolved_information": safe_list(
            result.get("resolved_information", [])
        ),
        "unresolved_issues": safe_list(
            result.get("unresolved_issues", [])
        ),
        "resolution_summary": result.get(
            "resolution_summary",
            "No conflict summary available."
        )
    }


# ============================================================
# 9. CONFIDENCE SCORING
# ============================================================

def calculate_confidence(verification, sources, conflicts, credibility):
    """Weighted heuristic; it is an engineering estimate, not a probability."""

    results = verification.get("verification", []) if isinstance(verification, dict) else []
    status_weights = {
        "supported": 1.0,
        "partially_supported": 0.5,
        "unsupported": 0.0,
        "contradicted": 0.0
    }
    claim_scores = [
        status_weights.get(str(item.get("status", "unsupported")).lower(), 0.0)
        for item in results if isinstance(item, dict)
    ]
    verification_score = (sum(claim_scores) / len(claim_scores)) if claim_scores else 0.0

    # Agent 4 ratings are mapped transparently; Unknown is neutral, not High.
    rating_weights = {"high": 0.9, "medium": 0.65, "low": 0.3, "unknown": 0.5}
    credibility_items = credibility.get("credibility", []) if isinstance(credibility, dict) else []
    source_credibility_scores = [
        rating_weights.get(str(item.get("rating", "Unknown")).lower(), 0.5)
        for item in credibility_items if isinstance(item, dict)
    ]
    credibility_score = (sum(source_credibility_scores) / len(source_credibility_scores)) if source_credibility_scores else (0.5 if sources else 0.0)

    relevance_scores = []
    for source in sources:
        try:
            relevance_scores.append(max(0.0, min(1.0, float(source.get("relevance_score", 0.0)))))
        except (TypeError, ValueError):
            relevance_scores.append(0.0)
    relevance_score = (sum(relevance_scores) / len(relevance_scores)) if relevance_scores else 0.0

    conflict_items = safe_list(conflicts.get("conflicts", []))
    unresolved_items = safe_list(conflicts.get("unresolved_issues", []))
    conflict_penalty = min(0.10 * len(conflict_items) + 0.10 * len(unresolved_items), 1.0)
    conflict_score = 1.0 - conflict_penalty

    # Weights sum to 100: verification 50, credibility 25,
    # relevance 15, conflict resolution 10.
    raw_score = (
        verification_score * 50
        + credibility_score * 25
        + relevance_score * 15
        + conflict_score * 10
    )

    # No evidence or no claim audit must never look confident.
    if not sources:
        raw_score = min(raw_score, 10)
    if not claim_scores:
        raw_score = min(raw_score, 20)

    confidence_value = max(0, min(100, round(raw_score)))
    label = "High" if confidence_value >= 80 else "Medium" if confidence_value >= 50 else "Low"

    breakdown = {
        "claim_verification": round(verification_score * 100),
        "source_credibility": round(credibility_score * 100),
        "source_relevance": round(relevance_score * 100),
        "conflict_resolution": round(conflict_score * 100),
        "weights": {
            "claim_verification": 50,
            "source_credibility": 25,
            "source_relevance": 15,
            "conflict_resolution": 10
        }
    }

    note = (
        "Heuristic estimate: 50% claim verification, 25% source credibility, "
        "15% source relevance, and 10% conflict resolution. It is not a "
        "calibrated probability of correctness."
    )

    return {
        "confidence": confidence_value,
        "confidence_score": confidence_value,
        "confidence_percentage": confidence_value,
        "confidence_label": label,
        "confidence_note": note,
        "confidence_breakdown": breakdown
    }


# ============================================================
# 10. AGENT 6 - FINAL RESPONSE AGENT
# ============================================================

def agent_6_final_response(
    query,
    draft_answer,
    verification,
    credibility,
    conflicts,
    confidence
):

    print("\n[AGENT 6] Preparing verified final response...")

    messages = [
        {
            "role": "system",
            "content": """
You are the Final Response Agent.

Prepare a clear and useful final answer.

Rules:

1. Answer the user's actual question.
2. Preserve information supported by evidence.
3. Correct or remove contradicted claims.
4. Clearly mention important uncertainty.
5. Do not claim that unsupported facts are verified.
6. Use simple, readable language.
7. Do not invent citations.

Return valid JSON:

{
    "answer": "Final answer",
    "verification_status": "Partially verified",
    "caveats": []
}
"""
        },
        {
            "role": "user",
            "content": f"""
USER QUESTION:
{query}

DRAFT ANSWER:
{draft_answer}

CLAIM VERIFICATION:
{json.dumps(verification, ensure_ascii=False)}

SOURCE CREDIBILITY:
{json.dumps(credibility, ensure_ascii=False)}

CONFLICT ANALYSIS:
{json.dumps(conflicts, ensure_ascii=False)}

CONFIDENCE:
{json.dumps(confidence, ensure_ascii=False)}

Prepare the final answer.
"""
        }
    ]

    result = parse_json(call_ai(messages, max_tokens=300))

    return {
        "answer": result.get(
            "answer",
            result.get("result", draft_answer)
        ),
        "verification_status": result.get(
            "verification_status",
            verification.get("overall_status", "Not fully verified")
        ),
        "caveats": safe_list(result.get("caveats", []))
    }


# ============================================================
# 11. COMPLETE SIX-AGENT PIPELINE
# ============================================================

def run_six_agent_pipeline(query, document_ids=None):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Please enter a valid question.")

    query = query.strip()

    print("\n" + "=" * 60)
    print("SIX-AGENT VERIFIED AI CHATBOT")
    print("=" * 60)

    # Agent 1
    retrieval = agent_1_retrieval(
        query,
        document_ids=document_ids
    )

    sources = retrieval["sources"]
    evidence = retrieval["evidence"]

    # Agent 2
    generation = agent_2_generate_answer(
        query,
        evidence
    )

    # Agents 3 and 4 are independent after Agent 2.
    # Run them concurrently to reduce total response time.
    with ThreadPoolExecutor(max_workers=2) as executor:
        verification_future = executor.submit(
            agent_3_verify_claims,
            generation["claims"],
            evidence
        )
        credibility_future = executor.submit(
            agent_4_source_credibility,
            sources
        )

        verification = verification_future.result()
        credibility = credibility_future.result()

    # Agent 5
    conflicts = agent_5_resolve_conflicts(
        query,
        generation["claims"],
        verification,
        sources
    )

    # Confidence calculation
    confidence = calculate_confidence(
        verification,
        sources,
        conflicts,
        credibility
    )

    # Agent 6
    final = agent_6_final_response(
        query,
        generation["draft_answer"],
        verification,
        credibility,
        conflicts,
        confidence
    )

    # Prepare source list for frontend
    citations = []

    for source in sources:

        citations.append({
            "source": source.get("source", "Unknown"),
            "url": source.get("url", ""),
            "content": source.get("content", "")
        })

    limitations = []

    if not sources:
        limitations.append(
            "No supporting documents or internet evidence were retrieved."
        )

    if generation["unsupported_information"]:
        limitations.extend(
            generation["unsupported_information"]
        )

    if conflicts["unresolved_issues"]:
        limitations.extend(
            conflicts["unresolved_issues"]
        )

    result = {

        "answer": final["answer"],

        "confidence": confidence["confidence"],

        "confidence_score": confidence["confidence"],

        "confidence_percentage": confidence["confidence"],

        "confidence_label": confidence["confidence_label"],

        "confidence_note": confidence["confidence_note"],

        "confidence_breakdown": confidence["confidence_breakdown"],

        "verification": {
            "overall_status": verification["overall_status"],
            "claims": verification["verification"],
            "final_status": final["verification_status"]
        },

        "credibility": credibility,

        "conflicts": conflicts,

        "caveats": final["caveats"],

        "citations": citations,

        "sources": citations,

        "agents": {
            "agent_1_retrieval": {
                "status": "completed",
                "sources_found": len(sources)
            },

            "agent_2_answer_generation": {
                "status": "completed",
                "claims": generation["claims"]
            },

            "agent_3_claim_verification": {
                "status": "completed",
                "result": verification
            },

            "agent_4_source_credibility": {
                "status": "completed",
                "result": credibility
            },

            "agent_5_conflict_resolution": {
                "status": "completed",
                "result": conflicts
            },

            "agent_6_final_response": {
                "status": "completed"
            }
        },

        "retrieval_status": (
            "evidence_found" if sources else "no_evidence"
        ),

        "total_sources": len(sources),

        "claims": generation["claims"],

        "limitations": limitations
    }

    print("\n" + "=" * 60)
    print("SIX-AGENT PIPELINE COMPLETED")
    print("=" * 60)

    print("\nFINAL ANSWER:")
    print(result["answer"])

    print("\nCONFIDENCE:")
    print(
        f'{result["confidence"]}% '
        f'({result["confidence_label"]})'
    )

    print("\nVERIFICATION:")
    print(result["verification"]["overall_status"])

    print("\nSOURCES FOUND:")
    print(result["total_sources"])

    return result


# ============================================================
# 12. TERMINAL TEST
# ============================================================

if __name__ == "__main__":

    print("\nSIX-AGENT VERIFIED AI CHATBOT")

    question = input("\nEnter your question: ").strip()

    if not question:
        print("Please enter a question.")
    else:

        try:

            output = run_six_agent_pipeline(question)

            print("\n\nFINAL RESULT")
            print("-" * 50)

            print("\nAnswer:")
            print(output["answer"])

            print(
                f"\nConfidence: {output['confidence']}%"
            )

            print(
                f"Confidence Level: {output['confidence_label']}"
            )

            print(
                "\nVerification Status:",
                output["verification"]["overall_status"]
            )

            print("\nSources:")

            for source in output["sources"]:
                print(
                    "-",
                    source["source"],
                    source.get("url", "")
                )

        except Exception as error:

            print("\nPipeline failed:")
            print(error)