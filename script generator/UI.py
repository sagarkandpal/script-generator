# app.py
import streamlit as st
import time
from typing import TypedDict
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="🎬 Video Script Generator",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for animations and styling
st.markdown("""
<style>
    /* Animations */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes pulse {
        0%, 100% {
            transform: scale(1);
        }
        50% {
            transform: scale(1.05);
        }
    }
    
    @keyframes shimmer {
        0% {
            background-position: -1000px 0;
        }
        100% {
            background-position: 1000px 0;
        }
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(-20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Main container animation */
    .main-container {
        animation: fadeInUp 0.6s ease-out;
    }
    
    /* Card animations */
    .stExpander {
        animation: slideIn 0.5s ease-out;
    }
    
    /* Button hover effect */
    .stButton button {
        transition: all 0.3s ease !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    
    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0,0,0,0.2) !important;
    }
    
    /* Progress bar animation */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcb77, #4d96ff) !important;
        background-size: 300% 100% !important;
        animation: shimmer 2s infinite linear !important;
    }
    
    /* Result box styling */
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        animation: fadeInUp 0.8s ease-out;
        margin: 1rem 0;
    }
    
    /* Status indicators */
    .status-complete {
        color: #00b894;
        font-weight: 600;
    }
    
    .status-processing {
        color: #fdcb6e;
        font-weight: 600;
        animation: pulse 1s infinite;
    }
    
    /* Responsive text */
    @media (max-width: 768px) {
        .result-box {
            padding: 1rem;
        }
        h1 {
            font-size: 1.8rem !important;
        }
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Step indicator styling */
    .step-indicator {
        display: flex;
        justify-content: space-between;
        margin: 2rem 0;
        position: relative;
    }
    
    .step {
        flex: 1;
        text-align: center;
        padding: 0.5rem;
        background: #f8f9fa;
        border-radius: 8px;
        margin: 0 5px;
        transition: all 0.3s ease;
    }
    
    .step.active {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        transform: scale(1.05);
    }
    
    .step.completed {
        background: #00b894;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Define state
class pipelineState(TypedDict):
    raw_input: str
    video_duration: str
    edited_text: str
    script_text: str
    final_output: str

# Initialize LLM
@st.cache_resource
def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

llm = get_llm()

import re

def duration_to_words(duration_str: str) -> int:
    duration_str = duration_str.lower()
    numbers = re.findall(r'\d+', duration_str)
    num = int(numbers[0]) if numbers else 1

    if "sec" in duration_str:
        seconds = num
    elif "min" in duration_str:
        seconds = num * 60
    else:
        seconds = 60

    return int(seconds * 2.5)


# Node functions
def editor_node(state: pipelineState) -> dict:
    """Stage 1: Cleans up grammar, removes typos, and refines the tone."""
    prompt = (
        "You are an expert copyeditor. Clean up the following raw text."
        "Fix any grammatical error, spelling mistakes and smooth out the transition"
        "while keeping the core messages intact. "
        "If the same point or sentiment is repeated multiple times, consolidate it into ONE clear statement. "
        "Return only the edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )
    
    response = llm.invoke(prompt)
    return {"edited_text": response.content.strip()}

def scriptwriter_node(state: pipelineState) -> dict:
    """Stage 2: Formats the clean text into an engaging video script with duration control."""
    target_words = duration_to_words(state.get('video_duration', '1 minute'))
    
    prompt = (
        "You are a YouTuber talking directly to camera, like you're texting a close friend. "
        f"STRICT REQUIREMENT: Write EXACTLY {target_words} words (±15 words).\n\n"
        "BANNED (never use these): 'embark on a journey', 'in this video', 'wild ride', "
        "'unlock your potential', 'game-changer', 'buckle up', 'the world of', overly dramatic phrases.\n\n"
        "CRITICAL - NO REPETITION RULE:\n"
        "- Never repeat the same idea, phrase, or sentiment more than once, even in different words\n"
        "- Do NOT pad length by restating previous points - if you run out of new content, "
        "add a NEW angle, example, fact, or specific detail instead\n"
        "- Each sentence must introduce something the viewer hasn't heard yet in this script\n"
        "- If the source text is short, EXPAND with concrete examples, mini-stories, or specific details "
        "related to the topic - do not stretch by repeating the same message\n\n"
        "STRUCTURE for longer scripts:\n"
        "1. Hook (grab attention)\n"
        "2. Context/why it matters\n"
        "3. Main content - break into distinct sub-points, each with NEW information\n"
        "4. Specific example or story\n"
        "5. Clear closing thought (state it ONCE, don't circle back to it repeatedly)\n\n"
        "DO THIS INSTEAD:\n"
        "- Talk like you're explaining to a friend over chai, not narrating a movie trailer\n"
        "- Short sentences. Casual words. Real talk.\n"
        "- No poetic/motivational fluff, just direct and practical\n\n"
        "Return only the script content.\n\n"
        f"Edited Text:\n{state['edited_text']}"
    )

    response = llm.invoke(prompt)
    return {"script_text": response.content.strip()}


def translator_node(state: pipelineState) -> dict:
    """Stage 3: Converts script into natural Hinglish with duration in mind."""
    prompt = (
        "You are an expert content localizer for the Indian market. Take the following script "
        "and convert it into natural, flowing 'hinglish'. Do not simply translate it sentence-by-sentence "
        "or repeat information. Alternate comfortably between Hindi and English phrases just as a creator "
        "would on a live stream. "
        f"The script should be appropriate for a {state['video_duration']} video. "
        "Ensure the tone is conversational and relatable for an Indian audience. "
        "Keep the same high energy and casual tone as the original — don't make it sound formal or textbook-like. "
        "Return only the final Hinglish text.\n\n"
        f"Text:\n{state['script_text']}"
    )
    response = llm.invoke(prompt)
    return {"final_output": response.content.strip()}

# Build graph
@st.cache_resource
def build_graph():
    graph = StateGraph(pipelineState)
    graph.add_node("editor", editor_node)
    graph.add_node("scriptwriter", scriptwriter_node)
    graph.add_node("translator", translator_node)
    graph.add_edge(START, "editor")
    graph.add_edge('editor', "scriptwriter")
    graph.add_edge('scriptwriter', "translator")
    graph.add_edge('translator', END)
    return graph.compile()

app = build_graph()

# Main UI
def main():
    # Header
    st.markdown('<div class="main-container">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <h1 style='text-align: center; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3rem;'>
        🎬 Video Script Generator
        </h1>
        <p style='text-align: center; color: #666; font-size: 1.1rem;'>
        Transform your ideas into engaging scripts in 3 simple steps
        </p>
        """, unsafe_allow_html=True)
    
    # Step indicators
    st.markdown("""
    <div class="step-indicator">
        <div class="step" id="step1">📝 Step 1: Edit</div>
        <div class="step" id="step2">✍️ Step 2: Script</div>
        <div class="step" id="step3">🌏 Step 3: Translate</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Input section
    with st.container():
        st.markdown("### 📝 Enter Your Content")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            raw_text = st.text_area(
                "Raw Text Input",
                placeholder="Paste your raw content here... (e.g., lecture notes, blog post, or any text you want to convert to a video script)",
                height=200,
                key="raw_text"
            )
        
        with col2:
            st.markdown("### ⏱️ Video Duration")
            duration_options = ["30 seconds", "1 minute", "2 minutes", "3 minutes", "5 minutes"]
            duration = st.selectbox(
                "Select duration",
                options=duration_options,
                index=1,
                help="Choose how long your video should be"
            )
            
            # Quick tips
            st.markdown("---")
            st.markdown("""
            **💡 Tips:**
            - Longer text → Longer video
            - Be specific for better results
            - Check your content for clarity
            """)
    
    # Generate button with animation
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        generate_button = st.button(
            "🚀 Generate Script",
            use_container_width=True,
            type="primary"
        )
    
    # Process and display results
    if generate_button and raw_text.strip():
        # Show processing animation
        with st.spinner("🎬 Generating your script..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Simulate progress through nodes
                steps = [
                    (0.2, "📝 Editing content...", "step1"),
                    (0.5, "✍️ Writing script...", "step2"),
                    (0.8, "🌏 Translating to Hinglish...", "step3"),
                    (1.0, "✅ Complete!", "complete")
                ]
                
                # Update step indicators
                for progress, status, step_id in steps:
                    time.sleep(0.5)
                    progress_bar.progress(progress)
                    status_text.info(status)
                    
                    # Update step highlighting via JavaScript
                    if step_id != "complete":
                        st.markdown(f"""
                        <script>
                            document.querySelectorAll('.step').forEach(el => el.classList.remove('active', 'completed'));
                            document.getElementById('{step_id}').classList.add('active');
                        </script>
                        """, unsafe_allow_html=True)
                
                # Invoke the graph
                result = app.invoke({
                    "raw_input": raw_text,
                    "video_duration": duration
                })
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
                # Display results
                st.markdown("---")
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                
                # Tabs for different views
                tab1, tab2, tab3 = st.tabs(["🎬 Final Script", "📝 Edited Text", "✍️ Script Draft"])
                
                with tab1:
                    st.markdown(f"""
                    ### 🎯 Your Final Hinglish Script
                    **Duration:** {duration}
                    """)
                    st.markdown(f'<div style="background: rgba(255,255,255,0.1); padding: 1.5rem; border-radius: 10px; font-size: 1.1rem;">{result["final_output"]}</div>', unsafe_allow_html=True)
                    
                    # Copy button
                    st.download_button(
                        label="📋 Copy Script",
                        data=result["final_output"],
                        file_name="video_script.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                
                with tab2:
                    st.markdown("### 📝 Cleaned & Edited Text")
                    st.markdown(f'<div style="background: rgba(255,255,255,0.1); padding: 1.5rem; border-radius: 10px;">{result["edited_text"]}</div>', unsafe_allow_html=True)
                
                with tab3:
                    st.markdown("### ✍️ Full Script Draft")
                    st.markdown(f'<div style="background: rgba(255,255,255,0.1); padding: 1.5rem; border-radius: 10px;">{result["script_text"]}</div>', unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Success message with animation
                st.balloons()
                st.success("✅ Script generated successfully! 🎉")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("Please check your API key and try again.")
    
    elif generate_button and not raw_text.strip():
        st.warning("⚠️ Please enter some text to generate a script.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #999; font-size: 0.9rem; padding: 1rem;'>
        🚀 Powered by LangGraph & Groq | Made with ❤️
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()