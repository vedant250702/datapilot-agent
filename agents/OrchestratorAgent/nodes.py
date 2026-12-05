import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils.llm import get_LLM
from agents.OrchestratorAgent.schema import OrchestratorState, NextStepSchema, CompletedTaskSchema

from agents.ExtractionAgent.graph import ExtractAgent
from agents.ExtractionAgent.schema import ExtractAgentState
from agents.TransformationAgent.graph import TransformationAgent
from agents.TransformationAgent.schema import TransformingAgentState
# from agents.LoaderAgent.graph import load_app
# from agents.LoaderAgent.schema import LoaderAgentState
from agents.sql_analyst_Agent.graph import sql_analyst_agent
from agents.sql_analyst_Agent.schema import AgentSchema          # use your real class name

MAX_STEPS = 8

# only used to describe the agents to the LLM
AGENT_INFO = {
    "extractor":   "Reads links from the note or a links file in the sandbox, calls the APIs, saves CSV files.",
    "transformer": "Finds CSV files in a sandbox folder, cleans them, saves cleaned CSV files.",
    "loader":      "Finds cleaned CSV files in a folder, creates PostgreSQL tables, inserts rows.",
    "sql_analyst": "Answers questions and gives insights using read-only SQL on the loaded tables.",
}


def safe_invoke(chain, prompt):
    try:
        return chain.invoke(prompt)
    except Exception as e:
        print(f"[structured output failed] {type(e).__name__}: {str(e)[:120]}")
        return None


# ------------------------------------------------------------------
# Helper: write an agent's result into the orchestrator state
# ------------------------------------------------------------------
def record(state: OrchestratorState, agent, summary, ok):
    state.completed = [CompletedTaskSchema(agent=agent, summary=summary, success=ok)]
    state.step_cnt += 1
    state.messages = [f"{agent} {'finished' if ok else 'FAILED'} (step {state.step_cnt})"]
    print(state.messages[-1])
    return state


# ------------------------------------------------------------------
# 1. Decide next (LLM): structured output -> update orchestrator state
# ------------------------------------------------------------------
def decide_next(state: OrchestratorState):
    if state.step_cnt >= MAX_STEPS:
        state.next_agent, state.remaining = "finish", []
        state.messages = [f"[!] reached MAX_STEPS ({MAX_STEPS}), finishing"]
        return state

    llm = get_LLM("medium")
    menu = "\n".join(f"- {name}: {desc}" for name, desc in AGENT_INFO.items())
    done = "\n".join(f"{i}. [{'ok' if t.success else 'FAILED'}] {t.agent}: {t.summary}"
                     for i, t in enumerate(state.completed, start=1)) or "nothing yet"
    still = "\n".join(f"- {r}" for r in state.remaining) or "not analysed yet"

    prompt = f"""You are the orchestrator of a data pipeline. Decide the single NEXT step.

User request:
{state.user_query}

Available agents:
{menu}

Completed so far (oldest first):
{done}

Previously estimated remaining work:
{still}

Rules:
- Follow the user's request. Run only the stages they asked for.
- Never repeat a step that already succeeded.
- If a step FAILED, retry once with clearer guidance, or choose 'finish'.
- Choose 'finish' when everything the user asked for is done or nothing more can help.
- "guidance" is the ONLY thing the chosen agent sees. In 1 to 3 short sentences write:
  what is already done, the folders or files created (copy them from the completed list),
  and what it must do now. Never invent folder or file names.
- "remaining" lists the tasks still needed AFTER this step. Use [] if none.

Output: a JSON object with keys "agent", "guidance", "remaining", "reason". Never return an empty reply."""

    step:NextStepSchema = safe_invoke(llm.with_structured_output(NextStepSchema), prompt)

    if step is None or (step.agent != "finish" and step.agent not in AGENT_INFO):
        state.next_agent, state.remaining = "finish", []
        state.messages = ["[!] could not decide the next step, finishing"]
        return state

    state.next_agent = step.agent
    state.guidance = step.guidance
    state.remaining = step.remaining
    state.messages = [f"Next: {step.agent} | {step.reason}"]
    print(state.messages[-1])
    return state


# ------------------------------------------------------------------
# 2. One node per agent: fill ITS state, dict, invoke, update orchestrator
# ------------------------------------------------------------------
def extractor(state: OrchestratorState):
    print("Running extractor . . .")
    try:
        s = ExtractAgentState()
        s.user_query = state.guidance
        out = ExtractAgent.invoke(s.model_dump(), config={"recursion_limit": 100})
        return record(state, "extractor", out["report"], True)
    except Exception as e:
        return record(state, "extractor", f"{type(e).__name__}: {str(e)[:150]}", False)


def transformer(state: OrchestratorState):
    print("Running transformer . . .")
    try:
        s = TransformingAgentState()
        s.user_query = state.guidance
        out = TransformationAgent.invoke(s.model_dump(), config={"recursion_limit": 100})
        return record(state, "transformer", out["report"], True)
    except Exception as e:
        return record(state, "transformer", f"{type(e).__name__}: {str(e)[:150]}", False)


# def loader(state: OrchestratorState):
#     print("Running loader . . .")
#     try:
#         s = LoaderAgentState()
#         s.user_query = state.guidance
#         out = load_app.invoke(s.model_dump(), config={"recursion_limit": 100})
#         return record(state, "loader", out["report"], True)
#     except Exception as e:
#         return record(state, "loader", f"{type(e).__name__}: {str(e)[:150]}", False)


def sql_analyst(state: OrchestratorState):
    print("Running SQL analyst . . .")
    try:
        s = AgentSchema()
        s.user_query = state.guidance
        out = sql_analyst_agent.invoke(s.model_dump(), config={"recursion_limit": 100})
        return record(state, "sql_analyst", out["report"], True)
    except Exception as e:
        return record(state, "sql_analyst", f"{type(e).__name__}: {str(e)[:150]}", False)


# ------------------------------------------------------------------
# 3. Router + final report
# ------------------------------------------------------------------
def route_next(state: OrchestratorState):
    return "build_final_report" if state.next_agent == "finish" else state.next_agent


def build_final_report(state: OrchestratorState):
    lines = [f"Step {i} [{'ok' if t.success else 'FAILED'}] {t.agent}: {t.summary}"
             for i, t in enumerate(state.completed, start=1)]
    state.final_report = "\n\n".join(lines) or "Nothing was run."
    state.messages = ["Final report built"]
    return state