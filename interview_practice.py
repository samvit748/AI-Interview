import streamlit as st
import numpy as np
import time
import nltk
from faster_whisper import WhisperModel
import cohere
import warnings
import subprocess
import platform
import wave
from io import BytesIO
import re
from streamlit_ace import st_ace
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Interview Practice",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Gemini-Inspired CSS Theme ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=JetBrains+Mono:wght@400&display=swap');

    /* --- Root Variables for Gemini Theme --- */
    :root {
        --primary-bg: #1e1f20;         /* Gemini Dark Gray */
        --secondary-bg: #282a2d;       /* Slightly Lighter Gray */
        --card-bg: #282a2d;            /* Card Background */
        --text-color: #e3e3e3;         /* Off-white Text */
        --text-secondary: #9aa0a6;     /* Lighter Gray for subtitles */
        --header-color: #f1f3f4;       /* Bright White for Headers */
        --butn-color: #ff4b4b;
        --accent-color-blue: #8ab4f8;   /* Gemini Blue */
        --accent-color-purple: #c58af9; /* Gemini Purple */
        --accent-hover: #9ac2ff;       /* Lighter Blue for Hover */
        
        --border-color: rgba(255, 255, 255, 0.1); /* Subtle white border */
        --success-color: #57a773;      /* Softer Green */
        --warning-color: #f0a500;      /* Amber */
        --error-color: #e57373;        /* Softer Red */
        
        --border-radius: 12px;
        --border-radius-small: 8px;
        --shadow-soft: 0 4px 15px rgba(0, 0, 0, 0.2);
        --transition-fast: all 0.2s ease-in-out;
        --font-sans: 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif;
        --font-mono: 'JetBrains Mono', 'Fira Code', monospace;
    }

    /* --- Global Styles --- */
    html, body, [class*="st-"] {
        font-family: var(--font-sans);
        color: var(--text-color);
        background-color: var(--primary-bg);
    }
    
    .main {
        background-color: var(--primary-bg);
        border: none;
        padding: 2rem;
        margin-top: 1rem;
    }
    
    /* --- Enhanced Sidebar --- */
    [data-testid="stSidebar"] {
        background: #2a2d31 !important; /* More distinct gray */
        border-right: 2px solid var(--accent-color-blue);
        box-shadow: inset -1px 0 0 rgba(138, 180, 248, 0.1); /* Inner highlight */
}
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: var(--header-color);
        font-weight: 700;
    }
    
    /* --- Professional Input Styling --- */
    .stTextInput > div > div > input,
    .stTextArea > div > textarea,
    .stNumberInput > div > div > input,
    [data-baseweb="select"] > div {
        background: var(--secondary-bg) !important;
        color: var(--text-color) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: var(--border-radius-small) !important;
        transition: var(--transition-fast);
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > textarea:focus,
    .stNumberInput > div > div > input:focus {
        border-color: var(--accent-color-blue) !important;
        box-shadow: 0 0 0 3px rgba(138, 180, 248, 0.3) !important;
        background: var(--secondary-bg) !important;
    }
    
    /* --- Clean, Professional Button --- */
    .stButton > button {
        background-color: var(--butn-color) !important;
        color: #1e1f20 !important; /* Dark text on button */
        border: none !important;
        font-weight: 600 !important;
        border-radius: var(--border-radius-small) !important;
        transition: var(--transition-fast) !important;
        box-shadow: var(--shadow-soft);
    }
    
    .stButton > button:hover {
        background-color: var(--accent-hover) !important;
        color: #1e1f20 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    
    .stButton > button:active {
        transform: translateY(0px) !important;
    }

    /* --- Progress Bar --- */
    [data-testid="stProgressBar"] > div > div {
        background-image: linear-gradient(90deg, var(--accent-color-blue), var(--accent-color-purple));
    }
    
    /* --- Title & Card Enhancements --- */
    .header {
        font-size: 3.2rem;
        font-weight: 700;
        text-align: center;
        margin: 1.5rem 0;
        background: -webkit-linear-gradient(45deg, var(--accent-color-blue), var(--accent-color-purple));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .header-subtitle {
        font-size: 1.25rem;
        color: var(--text-secondary);
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 400;
    }
    
    .main-card {
        background: var(--card-bg);
        padding: 2rem;
        border-radius: var(--border-radius);
        border: 1px solid var(--border-color);
        box-shadow: var(--shadow-soft);
        height: 100%;
        transition: var(--transition-fast);
    }
            
            .main-card h3 {
   background-color: var(--card-bg);
}
    
    .main-card:hover {
        transform: scale(1.03);
        border-color: var(--accent-color-blue);
    }

    /* --- Clean Chat Messages --- */
    [data-testid="stChatMessage"] {
        background: var(--secondary-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: var(--border-radius) !important;
    }

    /* --- Modern Tabs --- */
    .stTabs [data-baseweb="tab-list"] {
        border-bottom: 2px solid var(--border-color);
        padding: 0;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-bottom: 3px solid transparent;
        border-radius: 0;
        padding: 0.75rem 0.5rem;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background: var(--secondary-bg) !important;
        color: var(--accent-color-blue) !important;
    }
    
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        color: var(--accent-color-blue) !important;
        font-weight: 600 !important;
        border-bottom: 3px solid var(--accent-color-blue) !important;
        box-shadow: none !important;
    }
    
    /* --- Expander & Alerts --- */
    [data-testid="stExpander"], [data-testid="stAlert"] {
        background: var(--secondary-bg) !important;
        border-radius: var(--border-radius) !important;
        border: 1px solid var(--border-color) !important;
    }

    /* --- Scrollbar --- */
    ::-webkit-scrollbar { width: 10px; }
    ::-webkit-scrollbar-track { background: var(--secondary-bg); }
    ::-webkit-scrollbar-thumb {
        background: var(--text-secondary);
        border-radius: 5px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: var(--accent-color-blue);
    }
</style>
""", unsafe_allow_html=True)


# --- NLTK Data Download ---
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        with st.spinner("Downloading language data (one-time setup)..."):
            nltk.download('punkt', quiet=True)

download_nltk_data()

# --- Session State Initialization ---
def init_session_state():
    default_values = {
        'interview_started': False, 'models_loaded': False,
        'current_question': 0, 'questions_asked': [],
        'interview_history': [], 'processing': False,
        'answer_submitted': False, 'feedback_generated': False,
        'current_answer': None, 'current_feedback': None,
        'current_question_type': 'general', 'input_method': 'audio',
        'code_content': '', 'text_answer': '', 'interview_scores': []
    }
    for key, value in default_values.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# --- Model Loading ---
@st.cache_resource
def load_models():
    """Load and cache the AI models."""
    try:
        api_key = "E4ufc3QveBSjxtwXwH2qu3IDNPQ06e5QErQoD9ez"
        if not api_key:
            st.error("Cohere API key not found. Please add it to your Streamlit secrets.", icon="🚨")
            st.stop()

        whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        co_client = cohere.ClientV2(api_key)
        return whisper_model, co_client
    except Exception as e:
        st.error(f" Error loading models: {e}. Please check your API key and dependencies.")
        st.stop()

# --- Core AI and Helper Functions ---
def speak(text):
    if not st.session_state.get('enable_tts', False): return
    system_os = platform.system()
    try:
        if system_os == "Windows":
            safe_text = text.replace("'", "''").replace('"', '""')
            cmd = f'powershell -Command "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak(\'{safe_text}\')"'
            subprocess.run(cmd, shell=True, check=True)
        elif system_os == "Darwin":
            subprocess.run(["say", text], check=True)
        else:
            subprocess.run(["espeak", text], check=True)
    except Exception as e:
        print(f"TTS Error: {e}")

def get_llm_response(prompt, co_client, **kwargs):
    try:
        response = co_client.chat(model="command-a-03-2025", messages=[{"role":"user", "content": prompt.format(**kwargs)}], temperature=0.3)
        return response.message.content[0].text.strip()
    except Exception as e:
        st.error(f"An error occurred with the AI model: {e}")
        return "Sorry, I encountered an error while processing your request."

def detect_question_type(question, co_client):
    """
    Uses LLM to determine if a question is coding-related or general/behavioral
    """
    try:
        prompt = """Analyze this interview question and classify it as either "coding" or "general".

A "coding" question requires writing, implementing, debugging, or explaining code/algorithms.
A "general" question is behavioral, conceptual, or theoretical.

Question: "{question}"

Respond with only one word: "coding" or "general\""""
        
        response = co_client.chat(
            model="command-a-03-2025", 
            messages=[{"role": "user", "content": prompt.format(question=question)}], 
            temperature=0.1  # Low temperature for consistent classification
        )
        
        classification = response.message.content[0].text.strip().lower()
        
        if 'coding' in classification:
            return 'coding'
        else:
            return 'general'
            
    except Exception as e:
        st.error(f"LLM classification error: {e}")
        # Fallback to keyword detection if LLM fails
        coding_keywords = ['write', 'code', 'implement', 'function', 'algorithm', 'program', 'debug']
        question_lower = question.lower()
        if any(keyword in question_lower for keyword in coding_keywords):
            return 'coding'
        return 'general'


def transcribe_audio(audio_file, whisper_model):
    if audio_file is None: return ""
    try:
        audio_bytes = audio_file.getvalue()
        with wave.open(BytesIO(audio_bytes), 'rb') as wav_file:
            frames = wav_file.readframes(-1)
            sample_rate = wav_file.getframerate()
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()

            if sample_width == 2:
                audio_data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            elif sample_width == 4:
                audio_data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                audio_data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
            
            if n_channels == 2:
                audio_data = audio_data.reshape(-1, 2).mean(axis=1)
            
            if sample_rate != 16000:
                try:
                    from scipy.signal import resample
                    target_length = int(len(audio_data) * 16000 / sample_rate)
                    audio_data = resample(audio_data, target_length)
                except ImportError:
                    st.warning("Scipy not installed, resampling might be less accurate. For best results: pip install scipy")
            
            segments, _ = whisper_model.transcribe(audio_data, language="en", beam_size=5)
            return " ".join(segment.text.strip() for segment in segments).strip()
    except Exception as e:
        st.error(f" Faster-Whisper transcription error: {e}")
        return ""

def extract_score(feedback):
    match = re.search(r'(\d+(?:\.\d+)?)\s*/\s*10', feedback, re.IGNORECASE)
    return float(match.group(1)) if match else 7.0

def create_score_chart(scores):
    if not scores: return None
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=list(range(1, len(scores) + 1)),
        y=scores,
        mode='lines+markers',
        name='Score',
        line=dict(
            color='#8ab4f8',  # Gemini Blue
            width=3,
            shape='spline'
        ),
        marker=dict(
            size=10,
            color='#8ab4f8',
            symbol='circle',
            line=dict(color='#f1f3f4', width=2)
        ),
        fill='tozeroy',
        fillcolor='rgba(138, 180, 248, 0.1)'
    ))

    avg_score = sum(scores) / len(scores)
    fig.add_hline(
        y=avg_score,
        line_dash="dash",
        line_color="#9aa0a6", # Text secondary
        line_width=2,
        annotation_text=f"Average: {avg_score:.1f}",
        annotation_position="bottom right"
    )

    fig.update_layout(
        title={
            'text': "Performance Progress",
            'font': {'size': 22, 'color': '#f1f3f4'},
            'x': 0.5
        },
        xaxis_title="Question Number",
        yaxis_title="Score (out of 10)",
        yaxis=dict(range=[0, 10.5], gridcolor='rgba(255, 255, 255, 0.1)'),
        xaxis=dict(gridcolor='rgba(255, 255, 255, 0.1)'),
        height=400,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e3e3e3')
    )
    return fig

def generate_question(co_client, topic, difficulty, job_description, asked_questions):
    prompt_type = "coding" if np.random.rand() < 0.4 else "general"
    if prompt_type == "coding":
        prompt = """You are an expert technical interviewer. Generate ONE practical coding interview question for a {difficulty} level candidate.
        - Job Description: {job_description}
        - Topic: {topic}
        - Previously Asked: {asked}
        Instructions: Create a unique, practical coding problem relevant to the job. It should be solvable in 4-7 minutes. Return ONLY the question text."""
    else:
        prompt = """You are an expert interviewer. Generate ONE behavioral or conceptual question for a {difficulty} level candidate.
        - Job Description: {job_description}
        - Topic: {topic}
        - Previously Asked: {asked}
        Instructions: Create a unique, open-ended question that probes real-world skills relevant to the job. Return ONLY the question text."""
    asked_str = ", ".join(asked_questions[-3:]) or "None"
    return get_llm_response(prompt, co_client, job_description=job_description, topic=topic, difficulty=difficulty, asked=asked_str)

def generate_feedback(co_client, question, answer, job_description, question_type):
    if question_type == 'coding':
        prompt = """As an expert coding interview coach, evaluate this solution.
        **Job:** {job_description}
        **Question:** {question}
        **Solution:**\n{answer}
        **Instructions:** Provide structured feedback with these exact markdown sections: ### Code Quality, ###  Logic & Efficiency, ###  Strengths, ###  Areas for Improvement, ###  Optimized Solution, and ###  Overall Score (out of 10 with justification)."""
    else:
        prompt = """As an expert interview coach, evaluate this response based on the job.
        **Job:** {job_description}
        **Question:** {question}
        **Answer:** {answer}
        **Instructions:** Provide structured, actionable feedback with these exact markdown sections: ###  Communication & Clarity, ###  Job Relevance, ###  Strengths, ###  Areas for Improvement, ###  Enhanced Answer Example, and ###  Overall Score (out of 10 with justification)."""
    return get_llm_response(prompt, co_client, job_description=job_description, question=question, answer=answer)

def reset_interview():
    st.session_state.clear()
    init_session_state()

# --- UI Display Functions ---
def display_answer_input_ui(question, question_type):
    if question_type == 'coding':
        st.info(" **Coding Challenge:** Provide your code solution below.")
        tab1, tab2 = st.tabs(["💻 Code Editor", "🎤 Explain Approach"])

        with tab1:
            st.markdown("### Write your solution:")
            code_content = st_ace(
                placeholder="# Write your Python solution here...\n# Take your time and think through the problem step by step",
                language='python',
                theme='tomorrow_night_bright',
                key="code_editor",
                height=400,
                value=st.session_state.get('code_content', ''),
                auto_update=True,
                font_size=15,
                tab_size=4,
                wrap=True
            )

            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button(" Submit Code Solution", key="submit_code", use_container_width=True):
                    if code_content.strip():
                        st.session_state.current_answer = f"```python\n{code_content}\n```"
                        st.session_state.code_content = code_content
                        st.session_state.answer_submitted = True
                        st.success("Code submitted! 🎉")
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        st.warning("Please write some code before submitting.")

            

        with tab2:
            st.markdown("**🎤 Record your explanation:**")
            st.info("Explain your approach and solution using voice recording.", icon="🎤")
            
            
            audio_file = st.audio_input("🎤 Click to record your explanation")
                
            if audio_file is not None:
                with st.spinner(" Transcribing your explanation..."):
                    answer = transcribe_audio(audio_file, st.session_state.whisper_model)
                    if answer:
                        st.success(" Audio transcribed successfully!")
                        st.session_state.current_answer = answer
                        st.session_state.answer_submitted = True
                        st.rerun()
                    else:
                        st.error(" No speech detected. Please try again or use text input.")

    else:
        st.info(" **Interview Question:** Choose your preferred input method below.")
        tab1, tab2 = st.tabs(["🎤 Voice Recording", "📝 Text Input"])

        with tab1:
            st.markdown("**🎤 Record your explanation:**")
            st.info("Explain your approach and solution using voice recording.", icon="🎤")
            
            
            audio_file = st.audio_input("🎤 Click to record your explanation")
                
            if audio_file is not None:
                with st.spinner(" Transcribing your explanation..."):
                    answer = transcribe_audio(audio_file, st.session_state.whisper_model)
                    if answer:
                        st.success(" Audio transcribed successfully!")
                        st.session_state.current_answer = answer
                        st.session_state.answer_submitted = True
                        st.rerun()
                    else:
                        st.error("❌ No speech detected. Please try again or use text input.")
        with tab2:
            st.markdown("### Type your answer:")
            text_answer = st.text_area(
                "Your answer:",
                height=250,
                key="text_input_general",
                value=st.session_state.get('text_answer', ''),
                placeholder="Take your time to provide a thoughtful, detailed answer..."
            )

            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button(" Submit Answer", key="submit_text_general", use_container_width=True):
                    if text_answer.strip():
                        st.session_state.current_answer = text_answer
                        st.session_state.text_answer = text_answer
                        st.session_state.answer_submitted = True
                        st.success("Answer submitted! 🎉")
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        st.warning("Please write an answer before submitting.")


def display_interview_ui():
    q_index = st.session_state.current_question

    col1, col2 = st.columns([4, 1])
    with col1:
        st.markdown(f"### Question {q_index + 1} of {st.session_state.num_questions}")
        st.progress((q_index) / st.session_state.num_questions)
    with col2:
        st.metric("Progress", f"{int((q_index / st.session_state.num_questions) * 100)}%")

    if q_index >= len(st.session_state.questions_asked):
        with st.spinner("🤖 Generating your next question..."):
            new_q = generate_question(
                st.session_state.co_client, st.session_state.interview_topic,
                st.session_state.difficulty_level, st.session_state.job_description,
                st.session_state.questions_asked
            )
            st.session_state.questions_asked.append(new_q)
            st.session_state.current_question_type = detect_question_type(new_q, st.session_state.co_client)
            speak(new_q)
            st.rerun()

    current_q = st.session_state.questions_asked[q_index]
    current_q_type = st.session_state.current_question_type

    # Display interview history
    for i, item in enumerate(st.session_state.interview_history):
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(f"**Q{i+1}:** {item['question']}")
        with st.chat_message("user", avatar="👤"):
            st.markdown(item['answer'])

    # Current question
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(f"###  Question {q_index + 1}")
        question_type_badge = "💻 Coding" if current_q_type == 'coding' else "💬 General"
        # st.markdown(f"**Type:** {question_type_badge}")
        st.markdown("---")
        st.markdown(current_q)

    if not st.session_state.answer_submitted:
        st.markdown("---")
        display_answer_input_ui(current_q, current_q_type)

    if st.session_state.answer_submitted:
        with st.chat_message("user", avatar="👤"):
            st.markdown(st.session_state.current_answer)

        if not st.session_state.feedback_generated:
            with st.spinner(" Analyzing your answer..."):
                feedback = generate_feedback(
                    st.session_state.co_client, current_q, st.session_state.current_answer,
                    st.session_state.job_description, current_q_type
                )
                st.session_state.current_feedback = feedback
                st.session_state.feedback_generated = True
                score = extract_score(feedback)
                st.session_state.interview_scores.append(score)
                st.rerun()

        if st.session_state.feedback_generated:
            st.markdown("---")
            with st.container():
                st.markdown("###  AI Performance Analysis")
                st.markdown(st.session_state.current_feedback)

                score = st.session_state.interview_scores[-1]
                if score >= 8:
                    st.success(f" Excellent work! Score: {score}/10")
                elif score >= 6:
                    st.info(f" Good job! Score: {score}/10")
                else:
                    st.warning(f" Room for improvement. Score: {score}/10")

            st.markdown("---")
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button(" Continue to Next Question", key="next_question", use_container_width=True):
                    st.session_state.interview_history.append({
                        'question': current_q, 'answer': st.session_state.current_answer,
                        'feedback': st.session_state.current_feedback, 'question_type': current_q_type,
                        'score': st.session_state.interview_scores[-1]
                    })
                    st.session_state.current_question += 1
                    st.session_state.answer_submitted = False
                    st.session_state.feedback_generated = False
                    st.session_state.code_content = ''
                    st.session_state.text_answer = ''
                    time.sleep(0.5)
                    st.rerun()
            with col2:
                if st.button("🏁 End Interview", key="end_early"):
                    st.session_state.current_question = st.session_state.num_questions
                    st.rerun()

def display_summary():
    st.markdown('<p class="header"> Interview Complete!</p>', unsafe_allow_html=True)
    st.markdown('<p class="header-subtitle">Congratulations on completing your practice session! 🚀</p>', unsafe_allow_html=True)

    if st.session_state.interview_scores:
        avg_score = sum(st.session_state.interview_scores) / len(st.session_state.interview_scores)

        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Average Score", f"{avg_score:.1f}/10",
                      delta=f"{avg_score - 7:.1f}" if avg_score != 7 else None)
        with col2:
            st.metric("🏆 Best Score", f"{max(st.session_state.interview_scores):.1f}/10")
        with col3:
            st.metric("📈 Growth", f"+{max(st.session_state.interview_scores) - min(st.session_state.interview_scores):.1f}")
        with col4:
            st.metric("✅ Questions", f"{len(st.session_state.interview_history)}")

        # Performance chart
        st.markdown("### 📈 Performance Progression")
        chart = create_score_chart(st.session_state.interview_scores)
        if chart:
            st.plotly_chart(chart, use_container_width=True)

    # Detailed review
    st.markdown("---")
    st.markdown("### 📋 Detailed Question Review")

    for i, item in enumerate(st.session_state.interview_history):
        score = item.get('score', 7.0)
        score_emoji = "🟢" if score >= 8 else "🟡" if score >= 6 else "🔴"
        question_type = "💻" if item.get('question_type') == 'coding' else "💬"

        with st.expander(f"{question_type} **Question {i+1}** {score_emoji} Score: {score}/10"):
            st.markdown(f"**❓ Question:**")
            st.markdown(f"> {item['question']}")

            st.markdown(f"**💭 Your Answer:**")
            st.markdown(item['answer'])

            st.markdown(f"**🤖 AI Feedback:**")
            st.markdown(item['feedback'])

    # Action buttons
    st.markdown("---")
    col1, col2 = st.columns([1, 3])

    with col1:
        if st.button(" Start New Interview", key="restart", use_container_width=True):
            reset_interview()
            time.sleep(0.5)
            st.rerun()

# --- Main Application ---
def main():
    if not st.session_state.models_loaded:
        st.markdown('<p class="header"> AI Interview Practice</p>', unsafe_allow_html=True)

        with st.spinner("🚀 Initializing AI models... Please wait."):
            st.session_state.whisper_model, st.session_state.co_client = load_models()
            st.session_state.models_loaded = True
            time.sleep(1)
            st.rerun()

    # Sidebar setup
    with st.sidebar:
        st.markdown("##  Interview Setup")
        st.markdown("---")

        st.markdown("###  Job Details")
        job_description = st.text_area(
            "Job Description", "", height=200, label_visibility="collapsed",
            placeholder=" Paste the complete job description here for the most relevant practice questions."
        )

        st.markdown("###  Configuration")
        interview_topic = st.text_input(
            " **Interview Focus**", "Python & Data Structures",
            help="Main technology or skill area to focus on"
        )

        difficulty_level = st.select_slider(
            " **Difficulty Level**",
            ["Beginner", "Intermediate", "Advanced"], value="Intermediate"
        )

        num_questions = st.slider(" Questions", 1, 20, 5, help="Number of questions in this session")
        enable_tts = st.checkbox("🔊 Text-to-Speech", False, help="Enable voice reading of questions")

        st.markdown("---")

        if not st.session_state.interview_started:
            if st.button(" Start Interview", key="start_interview", use_container_width=True):
                if not job_description.strip() or not interview_topic.strip():
                    st.error("Please provide both Job Description and Topic to begin.")
                else:
                    st.session_state.update({
                        'interview_started': True, 'job_description': job_description,
                        'interview_topic': interview_topic, 'difficulty_level': difficulty_level,
                        'num_questions': num_questions, 'enable_tts': enable_tts
                    })
                    st.rerun()
        else:
            st.markdown("###  Session Controls")
            if st.button(" View Summary", key="view_summary", use_container_width=True):
                st.session_state.current_question = st.session_state.num_questions
                st.rerun()

            if st.button(" Reset Session", key="reset_session", use_container_width=True):
                reset_interview()
                st.rerun()

        if st.session_state.interview_started:
            st.markdown("---")
            st.markdown("###  Session Info")
            st.info(f"**Topic:** {st.session_state.interview_topic}\n\n**Level:** {st.session_state.difficulty_level}")

            if st.session_state.interview_scores:
                latest_score = st.session_state.interview_scores[-1]
                st.metric("Latest Score", f"{latest_score}/10")

    # Main content area
    if not st.session_state.interview_started:
        st.markdown('<p class="header">✨ AI Interview Practice</p>', unsafe_allow_html=True)
        st.markdown('<p class="header-subtitle">Master your interview skills with AI-powered practice sessions tailored to your target job.</p>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="main-card">
                <h3> Personalized Questions</h3>
                <p>Get questions tailored to the specific job description and skill level you provide.</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="main-card">
                <h3> Instant AI Feedback</h3>
                <p>Receive detailed analysis and actionable improvement suggestions for every answer.</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="main-card">
                <h3> Code & Voice Support</h3>
                <p>Practice with coding challenges or behavioral questions using your voice or the built-in editor.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("###  Ready to get started?")
        st.markdown("1. **Paste** your target job description in the sidebar.")
        st.markdown("2. **Configure** your practice session settings.")
        st.markdown("3. **Click 'Start Interview'** to begin!")

    elif st.session_state.current_question >= st.session_state.num_questions:
        display_summary()
    else:
        display_interview_ui()

if __name__ == "__main__":
    main()