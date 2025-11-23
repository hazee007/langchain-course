from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """"Schema for the source used by the agent"""

    url: str = Field(description="The url of the source")

class AgentResponse(BaseModel):
    """"Schema for the agent response with answer and sources"""

    answer: str = Field(description="The answer to the user's question")
    sources: list[Source] = Field(default_factory=list, description="The sources of the agent response")

tools = [TavilySearch()]
agent = create_agent(model=ChatOpenAI(model="gpt-5"), tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="search for 3 job postings for an ai engineer using langchain in dubai on linkedin and list their details?")]}
    )
    print(result)


if __name__ == "__main__":
    main()
