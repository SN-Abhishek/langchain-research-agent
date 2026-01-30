# --- Core Imports ---
import os
from dotenv import load_dotenv
# --- LangChain Imports ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub
from langchain.memory import ConversationBufferMemory

# Load environment variables from the .env file
load_dotenv()

# --- 1. Initialize the Core Components ---
# Initialize the LLM (the "brain" of our agent)
# We are using Google's Gemini model for its speed and power.
# Temperature is set to 0.2 for more focused, less random responses.
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.2)

# Initialize the Tools (the "toolbox" for our agent)
# For this agent, our only tool is the Tavily Search API.
# max_results=3 tells it to return the top 3 search results.
# Note: 'tools' must be a list, so we can add more tools later.
tools = [TavilySearchResults(max_results=3)]


# Initialize the Memory
# This allows our agent to remember previous parts of the conversation.
# The 'memory_key' must match the key used in the prompt template.
memory = ConversationBufferMemory(memory_key="chat_history")

# --- 2. Create the Agent ---
# Get the prompt template from LangChain Hub
# This is a pre-built, battle-tested prompt for conversational ReAct agents.
# It includes placeholders for chat_history, input, tools, etc.
prompt = hub.pull("hwchase17/react-chat")


# Create the agent itself
# This function binds the LLM, the tools, and the prompt together into the agent's core logic.
agent = create_react_agent(llm, tools, prompt)

# Create the Agent Executor
# The executor is what actually runs the agent's Thought-Action-Observation loop.
# It manages the tools, memory, and the agent's reasoning process.
# verbose=True is our magic window to see the agent's internal thoughts.
agent_executor = AgentExecutor(
agent=agent,
tools=tools,
memory=memory,
verbose=True
)

# --- 3. Run the Agent in a Loop ---
# This is the main loop where we interact with our agent.
if __name__ == "__main__":
    print("Welcome to the Conversational Research Agent!")
    print("You can ask questions, and I'll use my tools to find answers.")
    print("Type 'exit' to quit.")
    while True:
        # Get input from the user
        user_input = input("You: ")
        # Check for exit condition
        if user_input.lower() == 'exit':
            print("Agent: Goodbye! It was a pleasure assisting you.")
            break
        # Invoke the agent executor with the user's input
        # The input must be a dictionary with the key "input".
        response = agent_executor.invoke({"input": user_input})
        # Print the agent's final output
        print("Agent:", response["output"])

