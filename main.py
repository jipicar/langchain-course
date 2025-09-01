import os

from dotenv import load_dotenv
from langchain.chains.question_answering.map_rerank_prompt import output_parser

load_dotenv()

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langsmith import Client

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

client = Client(
    api_key=os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"),
    api_url=os.getenv("LANGSMITH_ENDPOINT")
    or os.getenv(
        "LANGCHAIN_ENDPOINT"
    ),  # ex: https://eu.api.smith.langchain.com OU https://api.smith.langchain.com
)

tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4")
react_prompt = client.pull_prompt("react")
output_parser = PydanticOutputParser(pydantic_object=AgentResponse)

react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "agent_scratchpad", "tool_names"],
).partial(format_instructions=output_parser.get_format_instructions())

agent = create_react_agent(
    llm=llm, tools=tools, prompt=react_prompt_with_format_instructions
)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
extract_output = RunnableLambda(lambda x: x["output"])
parse_output = RunnableLambda(lambda x: output_parser.parse(x))

chain = agent_executor | extract_output | parse_output


def main():
    result = chain.invoke(
        input={
            "input": "Recherche trois besoins pour le pme wallones en matière d'ia et qui présentent une opportunité de marché non comblée en 2025"
        }
    )
    print(result)


if __name__ == "__main__":
    main()
