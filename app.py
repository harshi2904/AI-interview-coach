import json
import os
import re
import tempfile
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_NAME = "AI Interview Coaching System with NLP-Based Response Evaluation"

ROLE_QUESTION_BANK = {
    "Data Scientist": [
        "Tell me about yourself.",
        "Explain overfitting and how to prevent it.",
        "How do you handle missing data in a dataset?",
        "Describe an end-to-end machine learning project you worked on.",
        "Which evaluation metrics do you use and why?",
    ],
    "AI Engineer": [
        "Tell me about yourself.",
        "How would you deploy an LLM application in production?",
        "What is retrieval-augmented generation and when would you use it?",
        "How do you evaluate model latency and quality trade-offs?",
        "How do you handle prompt injection risks?",
    ],
    "Data Analyst": [
        "Tell me about yourself.",
        "How do you approach a new business problem with data?",
        "How do you validate data quality before analysis?",
        "Describe a dashboard you built and its business impact.",
        "What SQL optimization techniques do you use?",
    ],
    "ML Engineer": [
        "Tell me about yourself.",
        "How do you design a robust ML training pipeline?",
        "How do you monitor data drift and model drift?",
        "What is your strategy for model versioning and rollback?",
        "How do you optimize inference performance?",
    ],
}

POSITIVE_WORDS = {
    "strong",
    "improve",
    "improved",
    "success",
    "successful",
    "learned",
    "achieved",
    "impact",
    "optimized",
    "reliable",
    "scalable",
    "clear",
}

NEGATIVE_WORDS = {
    "difficult",
    "struggle",
    "struggled",
    "failed",
    "failure",
    "confused",
    "unclear",
    "problem",
    "issues",
    "error",
}

FILLER_WORDS = {"um", "uh", "like", "you know", "basically", "actually"}

STOPWORDS = {
    "a",
    "an",
    "and",
    "the",
    "is",
    "are",
    "to",
    "of",
    "for",
    "in",
    "on",
    "with",
    "how",
    "what",
    "why",
    "when",
    "do",
    "you",
    "your",
}

ROLE_KEYWORDS = {
    "Data Scientist": {
        "python", "sql", "statistics", "feature", "model", "experiment", "evaluation", "precision", "recall", "f1"
    },
    "AI Engineer": {
        "llm", "rag", "embedding", "latency", "prompt", "inference", "deployment", "monitoring", "safety", "api"
    },
    "Data Analyst": {
        "sql", "dashboard", "kpi", "business", "insight", "reporting", "tableau", "power", "analysis"
    },
    "ML Engineer": {
        "pipeline", "training", "serving", "drift", "mlops", "docker", "kubernetes", "feature", "inference", "monitoring", "versioning", "deployment"
    },
}

GENERIC_TECH_KEYWORDS = {
    "python", "sql", "model", "dataset", "feature", "api", "latency", "accuracy", "precision", "recall",
    "f1", "drift", "pipeline", "deployment", "monitoring", "scalable", "optimization"
}

PROJECT_KEYWORDS = {"project", "built", "implemented", "designed", "developed", "created", "led", "deployed"}
IMPACT_KEYWORDS = {"impact", "improved", "increase", "increased", "reduce", "reduced", "saved", "faster", "accuracy", "kpi", "%"}


def init_state() -> None:
    defaults = {
        "role": "Data Scientist",
        "resume_text": "",
        "resume_filename": "",
        "questions": [],
        "q_index": 0,
        "interview_data": [],
        "generated": False,
        "evaluation": None,
        "webcam_record_path": "",
        "webcam_record_q_index": -1,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def load_whisper_model(model_name: str):
    import whisper

    return whisper.load_model(model_name)


def load_wav_for_whisper(path: str) -> np.ndarray:
    import wave

    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    target_rate = 16000
    if sample_rate != target_rate and len(audio) > 1:
        x_old = np.linspace(0, len(audio) - 1, num=len(audio), dtype=np.float32)
        new_len = max(1, int(len(audio) * (target_rate / float(sample_rate))))
        x_new = np.linspace(0, len(audio) - 1, num=new_len, dtype=np.float32)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio.astype(np.float32)


def load_media_audio_with_av(path: str, target_rate: int = 16000) -> Optional[np.ndarray]:
    try:
        import av
    except Exception:
        return None

    try:
        container = av.open(path)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            return None

        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=target_rate)
        chunks: List[np.ndarray] = []

        for frame in container.decode(audio_stream):
            converted = resampler.resample(frame)
            frames = converted if isinstance(converted, list) else [converted]
            for fr in frames:
                arr = fr.to_ndarray()
                chunks.append(arr.reshape(-1))

        if not chunks:
            return None

        audio = np.concatenate(chunks).astype(np.float32) / 32768.0
        return audio
    except Exception:
        return None


def transcribe_file(path: str, model_name: str, fast_mode: bool, max_seconds: int, language: str) -> str:
    import whisper

    model = load_whisper_model(model_name)

    if path.lower().endswith(".wav"):
        audio = load_wav_for_whisper(path)
    else:
        audio = load_media_audio_with_av(path)
        if audio is None:
            audio = whisper.load_audio(path)

    if fast_mode and max_seconds > 0:
        audio = audio[: int(max_seconds * 16000)]

    lang_arg = None if language == "auto" else language
    result = model.transcribe(
        audio,
        language=lang_arg,
        fp16=False,
        task="transcribe",
        temperature=0,
        condition_on_previous_text=False,
    )
    return result.get("text", "").strip()


def transcribe_with_fallback(path: str, tx_cfg: Dict[str, object]) -> Tuple[str, str]:
    primary_model = str(tx_cfg["model_name"])
    primary_language = str(tx_cfg["language"])
    primary_fast_mode = bool(tx_cfg["fast_mode"])
    primary_max_seconds = int(tx_cfg["max_seconds"])

    attempts = [
        {
            "label": f"{tx_cfg['profile_label']} primary",
            "model_name": primary_model,
            "fast_mode": primary_fast_mode,
            "max_seconds": primary_max_seconds,
            "language": primary_language,
        },
        {
            "label": f"{tx_cfg['profile_label']} retry-full",
            "model_name": primary_model,
            "fast_mode": False,
            "max_seconds": 0,
            "language": primary_language,
        },
        {
            "label": "retry-auto-language",
            "model_name": "base",
            "fast_mode": False,
            "max_seconds": 0,
            "language": "auto",
        },
    ]

    last_error = ""
    for attempt in attempts:
        try:
            text = transcribe_file(
                path,
                model_name=str(attempt["model_name"]),
                fast_mode=bool(attempt["fast_mode"]),
                max_seconds=int(attempt["max_seconds"]),
                language=str(attempt["language"]),
            )
            if text:
                return text, str(attempt["label"])
        except Exception as exc:
            last_error = str(exc)

    if last_error:
        return "", f"error: {last_error[:140]}"
    return "", "all-retries-failed"


def estimate_audio_duration_seconds(path: str) -> float:
    if path.lower().endswith(".wav"):
        try:
            import wave

            with wave.open(path, "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate:
                    return round(frames / float(rate), 2)
        except Exception:
            pass

    # Best-effort duration for media files.
    audio = load_media_audio_with_av(path)
    if audio is not None and len(audio) > 0:
        return round(len(audio) / 16000.0, 2)
    return 0.0


def simple_sentiment(text: str) -> str:
    tokens = re.findall(r"\b\w+\b", text.lower())
    pos = sum(token in POSITIVE_WORDS for token in tokens)
    neg = sum(token in NEGATIVE_WORDS for token in tokens)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def infer_intent_keywords(question: str) -> set:
    q = question.lower()
    intents = set()
    if any(k in q for k in ["project", "describe", "built", "worked on"]):
        intents |= PROJECT_KEYWORDS
    if any(k in q for k in ["impact", "result", "measurable", "improve"]):
        intents |= IMPACT_KEYWORDS
    if any(k in q for k in ["deploy", "production", "pipeline", "serving"]):
        intents |= {"deploy", "production", "pipeline", "serving", "monitoring", "rollback"}
    if any(k in q for k in ["metric", "evaluation", "precision", "recall", "f1"]):
        intents |= {"metric", "evaluation", "precision", "recall", "f1", "auc", "accuracy"}
    return intents


def relevance_score(question: str, answer: str, role: str) -> float:
    q_tokens = [t for t in re.findall(r"\b\w+\b", question.lower()) if t not in STOPWORDS]
    a_tokens = re.findall(r"\b\w+\b", answer.lower())
    if not a_tokens:
        return 0.0

    q_set = set(q_tokens)
    a_set = set(a_tokens)
    overlap = len(q_set & a_set) / max(1, len(q_set))

    role_terms = ROLE_KEYWORDS.get(role, set()) | GENERIC_TECH_KEYWORDS
    role_alignment = len(a_set & role_terms) / max(1, min(10, len(role_terms)))

    intent_terms = infer_intent_keywords(question)
    intent_alignment = len(a_set & intent_terms) / max(1, min(8, len(intent_terms)))

    has_metric = 1.0 if re.search(r"\b\d+(\.\d+)?\s*%?\b", answer.lower()) else 0.0
    metric_bonus = 0.12 * has_metric

    # Exact question-token overlap is weak signal for spoken answers.
    score01 = (0.20 * overlap) + (0.40 * role_alignment) + (0.40 * intent_alignment) + metric_bonus

    # Completeness bump for project-style answers.
    has_project = 1.0 if any(k in answer.lower() for k in PROJECT_KEYWORDS) else 0.0
    has_impact = 1.0 if any(k in answer.lower() for k in IMPACT_KEYWORDS) else 0.0
    score01 += 0.10 * has_project + 0.10 * has_impact

    return round(max(0.0, min(score01 * 10.0, 10.0)), 2)


def quality_score(answer: str) -> float:
    tokens = re.findall(r"\b\w+\b", answer.lower())
    if not tokens:
        return 0.0

    word_count = len(tokens)
    sentence_count = max(1, len(re.findall(r"[.!?]", answer)))
    avg_sentence_len = word_count / sentence_count

    length_component = min(word_count / 70.0, 1.0)
    structure_component = 1.0 if 8 <= avg_sentence_len <= 32 else 0.75
    example_component = 1.0 if any(k in answer.lower() for k in PROJECT_KEYWORDS) else 0.6
    impact_component = 1.0 if any(k in answer.lower() for k in IMPACT_KEYWORDS) else 0.6
    filler_hits = sum(answer.lower().count(fw) for fw in FILLER_WORDS)
    filler_penalty = min(filler_hits * 0.03, 0.25)

    score = (
        (0.35 * length_component)
        + (0.25 * structure_component)
        + (0.20 * example_component)
        + (0.20 * impact_component)
        - filler_penalty
    )
    return round(max(0.0, min(score * 10.0, 10.0)), 2)


def final_answer_score(question: str, answer: str, role: str) -> Tuple[float, float, float]:
    rel = relevance_score(question, answer, role)
    qual = quality_score(answer)
    final = (0.55 * rel) + (0.45 * qual)

    # Prevent strong, complete answers from being trapped in mid-6 range.
    wc = len(re.findall(r"\b\w+\b", answer.lower()))
    has_metric = bool(re.search(r"\b\d+(\.\d+)?\s*%?\b", answer.lower()))
    has_project = any(k in answer.lower() for k in PROJECT_KEYWORDS)
    has_impact = any(k in answer.lower() for k in IMPACT_KEYWORDS)
    if wc >= 45 and has_project and has_impact:
        final = max(final, 7.4)
    if wc >= 65 and has_metric and has_project and has_impact:
        final = max(final, 8.0)

    if rel >= 7.0 and qual >= 7.0:
        final += 0.5

    final = round(min(final, 10.0), 2)
    return final, rel, qual


def extract_resume_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""

    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        return ""

    try:
        if name.endswith(".txt"):
            return raw_bytes.decode("utf-8", errors="ignore").strip()

        if name.endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(raw_bytes))
            pages = [(page.extract_text() or "") for page in reader.pages]
            return "\n".join(pages).strip()

        if name.endswith(".docx"):
            from docx import Document

            doc = Document(BytesIO(raw_bytes))
            return "\n".join(p.text for p in doc.paragraphs).strip()
    except Exception:
        return ""

    return ""


def extract_resume_keywords(resume_text: str, max_keywords: int = 6) -> List[str]:
    known_skills = [
        "python",
        "sql",
        "pytorch",
        "tensorflow",
        "scikit-learn",
        "mlops",
        "llm",
        "nlp",
        "tableau",
        "power bi",
        "aws",
        "azure",
        "gcp",
        "spark",
        "docker",
        "kubernetes",
        "statistics",
        "a/b testing",
    ]
    text = resume_text.lower()
    found = [skill for skill in known_skills if skill in text]
    return found[:max_keywords]


def fallback_resume_role_questions(role: str, resume_text: str, total: int = 5) -> List[str]:
    keywords = extract_resume_keywords(resume_text)
    personalized = []
    for keyword in keywords[:3]:
        personalized.append(
            f"You mentioned {keyword} in your resume. Describe a project where you used it and the measurable impact."
        )

    if not personalized:
        personalized = [
            "Walk me through one project in your resume and explain your exact contribution.",
            "Which challenge in your resume projects was hardest, and how did you solve it?",
            "What result from your resume are you most proud of, and how did you achieve it?",
        ]

    general = ROLE_QUESTION_BANK.get(role, ROLE_QUESTION_BANK["Data Scientist"])[:2]
    mixed = personalized + general

    unique = []
    seen = set()
    for question in mixed:
        key = question.lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(question)

    return unique[:total]


def try_llm_resume_role_questions(role: str, resume_text: str, total: int = 5) -> List[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return []

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resume_excerpt = re.sub(r"\s+", " ", resume_text)[:2500]
        prompt = (
            f"Generate {total} interview questions for role: {role}. "
            "Include 3 questions personalized from the resume and 2 general role-based questions. "
            "Return only a numbered list.\n"
            f"Resume:\n{resume_excerpt}"
        )
        response = client.responses.create(model="gpt-4.1-mini", input=prompt)
        text = response.output_text.strip()
        lines = [re.sub(r"^\s*\d+[\).:-]?\s*", "", line).strip() for line in text.splitlines()]
        questions = [line for line in lines if len(line) > 5]
        return questions[:total]
    except Exception:
        return []


def generate_hybrid_questions(role: str, resume_text: str, total: int = 5) -> List[str]:
    llm_questions = try_llm_resume_role_questions(role, resume_text, total=total)
    if llm_questions:
        return llm_questions
    return fallback_resume_role_questions(role, resume_text, total=total)


def heuristic_evaluation(interview_data: List[Dict]) -> Dict:
    if not interview_data:
        return {
            "overall_score": 0.0,
            "strengths": ["No answers available."],
            "improvements": ["Record and submit at least one answer."],
            "communication_feedback": "Not enough data.",
            "dimensions": {
                "Answer Quality": "Low",
                "Relevance": "Low",
                "Communication": "Low",
                "Technical Clarity": "Low",
            },
            "summary": "No evaluation possible.",
        }

    overall = round(sum(row.get("score", 0.0) for row in interview_data) / len(interview_data), 2)
    avg_rel = sum(row.get("relevance_score", 0.0) for row in interview_data) / len(interview_data)
    avg_qual = sum(row.get("quality_score", 0.0) for row in interview_data) / len(interview_data)
    avg_words = sum(row.get("word_count", 0) for row in interview_data) / len(interview_data)

    answer_quality = "Strong" if avg_qual >= 7.5 else "Moderate" if avg_qual >= 5.5 else "Needs work"
    relevance = "High" if avg_rel >= 7.5 else "Medium" if avg_rel >= 5.5 else "Low"
    communication = "Good" if avg_words >= 60 else "Medium" if avg_words >= 30 else "Needs work"
    technical = "Clear" if avg_rel >= 7 and avg_qual >= 7 else "Moderate" if avg_rel >= 5 else "Basic"

    strengths = ["You answered all questions consistently."]
    if avg_rel >= 7:
        strengths.append("Your answers were mostly relevant to the asked questions.")
    if avg_qual >= 7:
        strengths.append("Your responses had good detail and clarity.")

    improvements = []
    if avg_rel < 7:
        improvements.append("Stay closer to each question and mention role-specific keywords.")
    if avg_qual < 7:
        improvements.append("Improve answer quality with clearer structure and concrete examples.")
    improvements.append("Use concise sentences and avoid filler words.")

    return {
        "overall_score": overall,
        "strengths": strengths,
        "improvements": improvements,
        "communication_feedback": "Stronger relevance and specific examples will improve interview impact.",
        "dimensions": {
            "Answer Quality": answer_quality,
            "Relevance": relevance,
            "Communication": communication,
            "Technical Clarity": technical,
        },
        "summary": "Evaluation generated from relevance and answer quality signals.",
    }


def try_llm_evaluation(role: str, interview_data: List[Dict]) -> Dict:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {}

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        payload = {
            "role": role,
            "answers": [{"question": x["question"], "answer": x["answer"]} for x in interview_data],
        }
        prompt = (
            "Evaluate these interview answers based on quality and relevance to each question. "
            "Return strict JSON with keys: overall_score (0-10), strengths (list), improvements (list), "
            "communication_feedback (string), dimensions (object with Answer Quality, Relevance, Communication, Technical Clarity), summary (string). "
            f"Input: {json.dumps(payload, ensure_ascii=True)}"
        )
        response = client.responses.create(model="gpt-4.1-mini", input=prompt)
        text = response.output_text.strip()
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def reset_interview(questions: List[str], role: str) -> None:
    st.session_state.questions = questions
    st.session_state.q_index = 0
    st.session_state.interview_data = []
    st.session_state.generated = True
    st.session_state.evaluation = None
    st.session_state.role = role


def save_uploaded_file(uploaded_file, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name


def ensure_webcam_record_path(current_q_index: int) -> str:
    if (
        st.session_state.webcam_record_q_index != current_q_index
        or not st.session_state.webcam_record_path
        or not os.path.exists(st.session_state.webcam_record_path)
    ):
        st.session_state.webcam_record_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        st.session_state.webcam_record_q_index = current_q_index
    return st.session_state.webcam_record_path


def capture_input_file(current_q_index: int) -> Tuple[str, str]:
    input_mode = st.radio("Answer mode", ["Voice (Audio)", "Video (Upload/Record)"], horizontal=True)

    if input_mode == "Voice (Audio)":
        audio = st.audio_input("Record your answer")
        if audio is None:
            return "", input_mode
        return save_uploaded_file(audio, ".wav"), input_mode

    video_mode = st.radio("Video source", ["Webcam (in-page)", "Upload video file"], horizontal=True)

    if video_mode == "Upload video file":
        video = st.file_uploader("Upload video answer", type=["mp4", "webm", "mov", "m4v"], accept_multiple_files=False)
        if video is None:
            return "", "Upload video file"
        st.video(video)
        return save_uploaded_file(video, ".mp4"), "Upload video file"

    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        from aiortc.contrib.media import MediaRecorder
    except Exception:
        st.error("Webcam recorder dependency missing. Install streamlit-webrtc and aiortc.")
        return "", "Webcam (in-page)"

    record_path = ensure_webcam_record_path(current_q_index)

    st.caption("Click START, answer on camera, then click STOP. After STOP, click Submit Answer.")
    webrtc_ctx = webrtc_streamer(
        key=f"webcam-recorder-{current_q_index}",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": True, "audio": True},
        in_recorder_factory=lambda: MediaRecorder(record_path, format="mp4"),
        async_processing=True,
    )

    is_recorded = os.path.exists(record_path) and os.path.getsize(record_path) > 1024
    if webrtc_ctx and getattr(webrtc_ctx.state, "playing", False):
        st.info("Recording in progress. Click STOP before submitting.")
        return "", "Webcam (in-page)"

    if is_recorded:
        st.video(record_path)
        return record_path, "Webcam (in-page)"

    return "", "Webcam (in-page)"


def record_answer(question: str, role: str, tx_cfg: Dict[str, object], current_q_index: int) -> None:
    media_path, input_mode = capture_input_file(current_q_index)

    if st.button("Submit Answer", type="primary"):
        if not media_path:
            st.warning("Please record/upload an answer. For webcam mode: START -> STOP -> Submit.")
            return

        with st.spinner(f"Transcribing with Whisper ({tx_cfg['profile_label']})..."):
            answer_text, tx_attempt = transcribe_with_fallback(media_path, tx_cfg)

        if tx_attempt.startswith("error:"):
            st.warning("Transcription engine error. Please switch to Voice mode or share the error below.")
            st.code(tx_attempt)

        duration = estimate_audio_duration_seconds(media_path)
        words = len(re.findall(r"\b\w+\b", answer_text))
        score, rel_score, qual_score = final_answer_score(question, answer_text, role)

        st.session_state.interview_data.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "role": role,
                "question": question,
                "answer": answer_text,
                "input_mode": input_mode,
                "transcription_profile": tx_cfg["profile_label"],
                "transcription_attempt": tx_attempt,
                "speech_length": duration,
                "word_count": words,
                "sentiment": simple_sentiment(answer_text),
                "relevance_score": rel_score,
                "quality_score": qual_score,
                "score": score,
            }
        )

        st.session_state.q_index += 1
        st.session_state.webcam_record_path = ""
        st.session_state.webcam_record_q_index = -1
        st.rerun()


def get_transcription_config(profile: str, language_pref: str) -> Dict[str, object]:
    lang = "en" if language_pref == "English" else "auto"

    if profile == "Fast (recommended)":
        model_name = "tiny.en" if lang == "en" else "tiny"
        return {
            "profile_label": profile,
            "model_name": model_name,
            "fast_mode": True,
            "max_seconds": 75,
            "language": lang,
        }

    if profile == "Balanced":
        model_name = "base.en" if lang == "en" else "base"
        return {
            "profile_label": profile,
            "model_name": model_name,
            "fast_mode": True,
            "max_seconds": 180,
            "language": lang,
        }

    model_name = "small.en" if lang == "en" else "small"
    return {
        "profile_label": profile,
        "model_name": model_name,
        "fast_mode": False,
        "max_seconds": 0,
        "language": lang,
    }


def main() -> None:
    st.set_page_config(page_title=PROJECT_NAME, layout="wide")
    init_state()

    st.title(PROJECT_NAME)
    st.caption("Mock interview practice with voice/video input, transcription, relevance scoring, and feedback")

    with st.sidebar:
        st.subheader("Step 1 - Upload Resume")
        resume_file = st.file_uploader("Upload resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
        if resume_file is not None:
            parsed_resume = extract_resume_text(resume_file)
            st.session_state.resume_text = parsed_resume
            st.session_state.resume_filename = resume_file.name
            if parsed_resume:
                st.success(f"Resume loaded: {resume_file.name}")
            else:
                st.warning("Resume uploaded but text extraction failed. Try PDF/TXT with selectable text.")

        st.subheader("Step 2 - Choose Role")
        role_choice = st.selectbox("Choose a role", list(ROLE_QUESTION_BANK.keys()))
        custom_role = st.text_input("Or type a custom role")
        role = custom_role.strip() or role_choice

        st.subheader("Step 3 - Generate Questions")
        st.caption("Questions are mixed: resume-based + general role-based.")

        st.subheader("Transcription Speed")
        tx_profile = st.selectbox(
            "Profile",
            ["Fast (recommended)", "Balanced", "Accurate (slow)"],
            index=0,
            help="Fast uses a smaller model and shorter clip for quicker results.",
        )
        language_pref = st.selectbox("Language", ["English", "Auto detect"], index=0)
        tx_cfg = get_transcription_config(tx_profile, language_pref)

        if st.button("Start Interview", type="primary"):
            if not st.session_state.resume_text:
                st.error("Please upload your resume first.")
                st.stop()

            generated = generate_hybrid_questions(role, st.session_state.resume_text, total=5)
            if not generated:
                generated = ROLE_QUESTION_BANK.get(role, ROLE_QUESTION_BANK.get(role_choice, ROLE_QUESTION_BANK["Data Scientist"]))
            reset_interview(generated, role)
            st.rerun()

        if st.button("Reset Session"):
            for key in ["questions", "q_index", "interview_data", "generated", "evaluation"]:
                st.session_state[key] = [] if key in {"questions", "interview_data"} else 0 if key == "q_index" else None if key == "evaluation" else False
            st.session_state.webcam_record_path = ""
            st.session_state.webcam_record_q_index = -1
            st.rerun()

    if not st.session_state.generated:
        st.info("Start by uploading your resume, choosing a role, and clicking Start Interview in the sidebar.")
        return

    questions = st.session_state.questions
    idx = st.session_state.q_index
    role = st.session_state.role

    if st.session_state.resume_filename:
        st.caption(f"Resume: {st.session_state.resume_filename}")
    st.subheader(f"Role: {role}")

    if idx < len(questions):
        st.markdown(f"### Step 4 - Question {idx + 1} of {len(questions)}")
        current_question = questions[idx]
        st.write(current_question)
        st.markdown("### Step 5/6 - Record (Voice/Video) and Transcribe Answer")
        st.caption(
            f"Current transcription profile: {tx_cfg['profile_label']} ({tx_cfg['model_name']}, "
            f"language={tx_cfg['language']}, max_seconds={tx_cfg['max_seconds'] or 'full'})"
        )
        st.caption("If transcript is empty, the app automatically retries full-audio and auto-language.")
        record_answer(current_question, role, tx_cfg, idx)

        if st.session_state.interview_data:
            st.markdown("### Progress")
            progress_df = pd.DataFrame(st.session_state.interview_data)
            st.dataframe(
                progress_df[
                    [
                        "question",
                        "input_mode",
                        "transcription_profile",
                        "transcription_attempt",
                        "word_count",
                        "speech_length",
                        "sentiment",
                        "relevance_score",
                        "quality_score",
                        "score",
                    ]
                ],
                use_container_width=True,
            )
    else:
        st.success("Interview complete.")
        st.markdown("### Step 7 - Review Your Answers")

        for i, item in enumerate(st.session_state.interview_data, start=1):
            with st.expander(f"Question {i}", expanded=(i == 1)):
                st.write(f"**Question:** {item['question']}")
                st.write(f"**Input Mode:** {item.get('input_mode', 'Voice (Audio)')}")
                st.write(f"**Transcription Profile:** {item.get('transcription_profile', 'Fast (recommended)')}")
                st.write(f"**Transcription Attempt Used:** {item.get('transcription_attempt', 'unknown')}")
                st.write(f"**Your Answer:** {item['answer'] or '[No transcript captured]'}")
                st.write(
                    f"Speech Length: {item['speech_length']}s | Words: {item['word_count']} | Sentiment: {item['sentiment']} | "
                    f"Relevance: {item.get('relevance_score', 0)}/10 | Quality: {item.get('quality_score', 0)}/10 | Score: {item['score']}/10"
                )

        st.markdown("### Step 8/9 - AI Evaluation and Recommendations")
        if st.button("Evaluate Interview", type="primary"):
            llm_result = try_llm_evaluation(role, st.session_state.interview_data)
            st.session_state.evaluation = llm_result or heuristic_evaluation(st.session_state.interview_data)
            st.rerun()

        evaluation = st.session_state.evaluation
        if evaluation:
            st.metric("Overall Score", f"{evaluation.get('overall_score', 0)} / 10")

            col1, col2 = st.columns(2)
            with col1:
                st.write("**Strengths**")
                for s in evaluation.get("strengths", []):
                    st.write(f"- {s}")
            with col2:
                st.write("**Improvements**")
                for imp in evaluation.get("improvements", []):
                    st.write(f"- {imp}")

            st.write("**Communication Feedback**")
            st.write(evaluation.get("communication_feedback", "Not available"))

            st.write("**Recommendations by Area**")
            dims = evaluation.get("dimensions", {})
            for k in ["Answer Quality", "Relevance", "Communication", "Technical Clarity"]:
                st.write(f"- {k}: {dims.get(k, 'Not available')}")

            st.caption(evaluation.get("summary", ""))

        st.markdown("### Data Science Extension - Stored Interview Data")
        final_df = pd.DataFrame(st.session_state.interview_data)
        st.dataframe(final_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download JSON",
                data=json.dumps(st.session_state.interview_data, indent=2),
                file_name="interview_data.json",
                mime="application/json",
            )
        with c2:
            st.download_button(
                "Download CSV",
                data=final_df.to_csv(index=False),
                file_name="interview_data.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
