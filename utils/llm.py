from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

def get_LLM(level:str):

    llm=None
    level=level.lower()
    if level=="easy":
        llm=ChatOllama(model="qwen3:1.7b",temperature=0)
    elif level=="medium":
        llm=ChatOllama(model="qwen3:1.7b",temperature=0)
    elif level=="hard":
        llm=ChatOllama(model="qwen3:1.7b",temperature=0)
    elif level=="coding":
        llm=ChatOllama(model="qwen2.5-coder:3b",temperature=0)
    else:
        raise ValueError(f"Unsupported Level : {level}")

    return llm