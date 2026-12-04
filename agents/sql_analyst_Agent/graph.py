import os
import sys

from langchain.messages import HumanMessage,AIMessage
from langgraph.graph import StateGraph,START,END


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..")))

from agents.sql_analyst_Agent.nodes import (
    curate_question, prompt_query_context, generate_sql_query,
    is_safe_sql, cancelled_sql, executing_sql_query, represent_final_answer,
)
from agents.sql_analyst_Agent.schema import AgentSchema,JudgeLLMSchema


#-------------- Graph Building -------------#

sql_agent_graph=StateGraph(AgentSchema)

# Nodes
sql_agent_graph.add_node("curate_question", curate_question)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql_query", generate_sql_query)
sql_agent_graph.add_node("is_safe_sql", is_safe_sql)
sql_agent_graph.add_node("cancelled_sql", cancelled_sql)
sql_agent_graph.add_node("executing_sql_query", executing_sql_query)
sql_agent_graph.add_node("represent_final_answer", represent_final_answer)


sql_agent_graph.add_edge(START, "curate_question")
sql_agent_graph.add_edge("curate_question", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql_query")
sql_agent_graph.add_edge("generate_sql_query", "is_safe_sql")

def is_safe_sql_edge(state:AgentSchema)->str:
    if state.is_safe=="No":
        return "cancelled"
    else:
        return "execute"

sql_agent_graph.add_conditional_edges("is_safe_sql",is_safe_sql_edge,{"execute": "executing_sql_query", "cancelled": "cancelled_sql"})

sql_agent_graph.add_edge("executing_sql_query","represent_final_answer")
sql_agent_graph.add_edge("represent_final_answer", END)
sql_agent_graph.add_edge("cancelled_sql", END)


sql_analyst_agent=sql_agent_graph.compile()

if __name__ == "__main__":

    # Optional
    from IPython.display import display, Image
    img = Image(sql_analyst_agent.get_graph().draw_mermaid_png())
    with open("sql_analyst_graph.png", "wb") as f:
        f.write(img.data)
    input_schema = {
        "messages": [],
        "user_question": "Can you find the details of the unique vehicle names?",
        "curated_question": "",
        "prompt_query_context": "",
        "is_safe": "No",
        "justification": "",
        "generated_sql_query": "",
        "sql_query_execution_result": "",
        "final_answer": ""
    }
    response=sql_analyst_agent.invoke(input_schema)
    import json
    with open("./test.json","w",encoding="utf-8") as file:
        json.dump(dict(response),file,indent=2,ensure_ascii=False, default=str)
    # print(response)
    