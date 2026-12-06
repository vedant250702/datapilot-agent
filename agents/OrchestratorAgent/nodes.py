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
    # "loader":      "Finds cleaned CSV files in a folder, creates PostgreSQL tables, inserts rows.",
    "sql_analyst": "Answers questions and gives insights using read-only SQL on the loaded tables.",
}


def safe_invoke(chain, prompt):
    try:
        return chain.invoke(prompt)
    except Exception as e:
        print(f"[structured output failed] {type(e).__name__}: {str(e)[:120]}")
        return None


# ------------------------------------------------------------------
# Helper: summarise an agent's report (LLM) and write it into the orchestrator state
# ------------------------------------------------------------------
def record(state: OrchestratorState, agent, report, ok):
    summary = report
    if ok:                                                    # a failure message is already short, keep it as is
        prompt = f"""Summarise in 2 to 4 sentences what the "{agent}" agent just did.

                Task it was given:
                {state.guidance}

                Its report:
                {report[:10000]}

                Rules:
                - Say which files, folders or tables it created and give their FULL paths or names.
                - Say clearly if anything failed or was skipped.
                - Use ONLY the report above. Never invent files, folders or numbers.
                - Return ONLY the summary text."""

        result = safe_invoke(get_LLM("medium"), prompt)       # None if the LLM call failed
        summary = result.content.strip() if result else ""
        summary = summary or report                           # fallback: the plain report

    state.completed = [CompletedTaskSchema(agent=agent, summary=summary, success=ok)]
    state.step_cnt += 1
    state.messages = [f"{agent} {'finished' if ok else 'FAILED'} (step {state.step_cnt})"]
    print(state.messages[-1])
    return state





# ------------------------------------------------------------------
# 2. Decide next (LLM): structured output -> update orchestrator state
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

    latest = state.completed[-1] if state.completed else None
    latest_text = (f"[{'ok' if latest.success else 'FAILED'}] {latest.agent}: {latest.summary}"
                   if latest else "none")

    prompt = f"""You are the orchestrator of a data pipeline. Decide the single NEXT step.

                User request:
                {state.user_query}

                Available agents:
                {menu}

                Completed so far (oldest first):
                {done}

                LATEST RESULT (read this carefully):
                {latest_text}

                Think in this order:
                1. What exactly did the user ask for?
                2. Does the LATEST RESULT already contain that? A question about the data is answered
                once the sql_analyst has given an answer. Cleaning is finished once the transformer
                reports cleaned files. Loading is finished once the loader reports tables.
                3. If yes: write that in "assessment", set done = true and agent = "finish".
                4. If no: choose the one agent whose job is the missing piece. Never choose an agent
                whose work is already in the Completed list unless it FAILED and a clearer
                instruction could fix it.

                "guidance": 1 to 3 short sentences with what is done, the folders, files or tables
                created (copy them from the Completed list), and what the agent must do now.
                Never invent names.

                Output: a JSON object with keys "assessment", "done", "agent", "guidance", "reason".
                Never return an empty reply."""

    step:NextStepSchema = safe_invoke(llm.with_structured_output(NextStepSchema), prompt)

    if step is None or (step.agent != "finish" and step.agent not in AGENT_INFO):
        state.next_agent, state.remaining = "finish", []
        state.messages = ["[!] could not decide the next step, finishing"]
        return state
    state.next_agent = step.agent
    state.guidance = step.guidance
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
        s.user_question = state.guidance
        out = sql_analyst_agent.invoke(s.model_dump(), config={"recursion_limit": 100})
        return record(state, "sql_analyst", out["final_answer"], True)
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