from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


tools = [TavilySearch(max_results=3)]
agent = create_agent(model=ChatOpenAI(model="gpt-5"), tools=tools)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="search for 3 job postings for a ai langchain engineer in the United Arab Emirates on linkedin and return the results in a list with the title, company, location, and url")]}
    )
    print(result)


if __name__ == "__main__":
    main()
