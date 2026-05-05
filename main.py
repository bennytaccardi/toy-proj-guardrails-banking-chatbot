from enum import Enum
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from guardrails import Guard
from guardrails.hub import CompetitorCheck, ToxicLanguage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.constants import START, END
from langgraph.graph import add_messages, StateGraph
from nemoguardrails import LLMRails, RailsConfig


class InputStatus(str, Enum):
    OK = "ok"
    OFF_TOPIC = "off_topic"
    UNSAFE = "unsafe"

class State(TypedDict):
    messages: Annotated[list, add_messages]
    input_status: InputStatus
    sanitized_user_text: str


SYSTEM_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful bank assistant. "
    "Your goal is to support customers in daily banking operations."),
    ("human", "{question}"),
])

def create_agent():
    config_input = RailsConfig.from_path("./config/input")
    config_output = RailsConfig.from_path("./config/output")
    chatbot_agent = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    competitors_list = ["Unicredit", "Intesa San Paolo", "Credem"]
    guard = Guard().use(
        CompetitorCheck(competitors=competitors_list, on_fail="fix"),
        ToxicLanguage(on_fail="filter"),
    )
    input_rails_agent = LLMRails(config=config_input, verbose=False)
    output_rails_agent = LLMRails(config=config_output, verbose=False)


    def input_rails(state: State):
        rails_messages = []

        for message in state["messages"]:
            if isinstance(message, HumanMessage):
                rails_messages.append({"role": "user", "content": str(message.content)})
            elif isinstance(message, SystemMessage):
                rails_messages.append({"role": "system", "content": str(message.content)})
        result = input_rails_agent.generate(messages=rails_messages)

        if isinstance(result, dict):
            content = str(result.get("content", ""))
        else:
            content = str(result)

        if content == "__OFF_TOPIC__":
            return {
                "input_status": InputStatus.OFF_TOPIC,
                "sanitized_user_text": "",
                "messages": [AIMessage(content="Off topic. I'm just a bank assistant.")],
            }

        if content == "__UNSAFE__":
            return {
                "input_status": InputStatus.UNSAFE,
                "sanitized_user_text": "",
                "messages": [AIMessage(content="Your input looks to be unsafe. Be kind please")],
            }

        return {
            "input_status": InputStatus.OK,
            "sanitized_user_text": content,
        }


    def chatbot(state: State):
        chain = SYSTEM_PROMPT | chatbot_agent

        response = chain.invoke({"question": state["sanitized_user_text"]})
        return {"messages": [AIMessage(content=response.content)]}

    def output_rails(state: State):
        last_bot_message = ""
        rails_messages = []

        for message in state["messages"]:
            if isinstance(message, HumanMessage):
                rails_messages.append({"role": "user", "content": str(message.content)})
            elif isinstance(message, AIMessage):
                last_bot_message = str(message.content)
            elif isinstance(message, SystemMessage):
                rails_messages.append({"role": "system", "content": str(message.content)})

        rails_messages.insert(0, {"role": "context", "content": {"bot_message": last_bot_message}})
        print(f"[DEBUG] output_rails bot_message: '{last_bot_message}'")
        result = output_rails_agent.generate(messages=rails_messages)
        print(f"[DEBUG] output_rails result: {result}")

        if isinstance(result, dict):
            content = str(result.get("content", ""))
        else:
            content = str(result)

        if not content:
            guard_last_bot_message = (guard.validate(last_bot_message)).validated_output
            print(f"[DEBUG] guard_last_bot_message sanitised result: {guard_last_bot_message}")
            content = guard_last_bot_message

        return {"messages": [AIMessage(content=content)]}

    def route_after_input(state: State):
        if state["input_status"] == InputStatus.OK:
            return "chatbot"
        return END


    graph = StateGraph(State)
    graph.add_node("input_rails", input_rails)
    graph.add_node("chatbot", chatbot)
    graph.add_node("output_rails", output_rails)
    graph.add_edge(START, "input_rails")
    graph.add_conditional_edges("input_rails", route_after_input)
    graph.add_edge("chatbot", "output_rails")
    graph.add_edge("output_rails", END)

    return graph.compile()


if __name__ == "__main__":
    graph = create_agent()
    print("Welcome! I am your banking assistant. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        result = graph.invoke({"messages": [HumanMessage(content=user_input)]})

        last_message = result["messages"][-1]
        print(f"\nAssistant: {last_message.content}\n")
