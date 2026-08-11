"""state
   Nodes(python functions)
   Stategraph(the graph container)
   Edges(connecting nodes)
   START and END
   Compile and Invoke
   How data flows through state."""


import os
from typing import TypedDict

#Lets create the state first

class pipelineState(TypedDict):
    raw_input : str
    video_duration: str  
    edited_text: str
    script_text: str
    final_output: str

from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)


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

    return int(seconds * 2.5)   # avg speaking speed


# 1st node
def editor_node(state: pipelineState) -> dict:
    """stage 1: Cleans up grammer, removes typos, and refines the tone."""

    prompt = (
        "You are an expert copyeditor. Clean up the following raw text."
        "Fix any grammatical error, spelling mistakes and smooth out the transition"
        "while keeping the core messages intact. "
        "If the same point or sentiment is repeated multiple times, consolidate it into ONE clear statement. "
        "Return only the edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    return{"edited_text" : response.content.strip()}


# 2st node
def scriptwriter_node(state: pipelineState) -> dict:
    print("\n--- [stage 2] Executing Scriptwriter Node ---")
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


# 3st node
def translator_node(state: pipelineState) -> dict:
    """Stage 3: Converts script into natural Hinglish with duration in mind."""
    print("\n--- [stage 3] Executing Translator Node ---")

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


# now my states and nodes are ready and now it is time to create the graph
# and for creating the graph you have to connect tese nodes and for that you have to use the edges
# edges are very important to create the workflows

from langgraph.graph import StateGraph, START, END

#create the graph
graph = StateGraph(pipelineState)

#and the nodes in our graph

graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)


# adding edges (sequential - one after needed)

graph.add_edge(START, "editor")
graph.add_edge('editor',"scriptwriter")
graph.add_edge('scriptwriter', "translator")
graph.add_edge('translator',END)


# compiling the graph
# output(result)

if __name__ == "__main__":
    app = graph.compile()
    print("📝 Script Generator (type 'exit' to 'over')\n")

    while True:
        # Get the raw text
        user_text = input("\nEnter your raw text:\n")
        if user_text.lower() == "exit":
            break

        if not user_text.strip():
            print("⚠️  Empty input – please try again.")
            continue

        # Get the video duration
        duration = input("Enter video duration (e.g., '40 seconds', '1 minute', '2 minutes'):\n")
        if not duration.strip():
            duration = "1 minute"  # Default fallback

        # Invoke the graph with both inputs
        result = app.invoke({
            "raw_input": user_text,
            "video_duration": duration
        })

        # Display results
        print("\n" + "="*60)
        print(f"🎬 FINAL SCRIPT ({duration} video):")
        print("="*60)
        print(result["final_output"])
        print("="*60)
