import tools
from langchain.agents import create_react_agent, AgentExecutor
import model
import prompts

def generate_code_agent(language, problem):
    """
    Generate code using a LangChain agent.

    Args:
        language (str): The programming language for the code.
        problem (str): The coding problem or task description.

    Returns:
        str: Generated code.
    """
    try:
        # Define tools for the agent
        tools_list = [tools.code_generator_tool()]

        # Initialize the agent with a code generation prompt template
        prompt_template = prompts.code_generator_agent()
        llm = model.create_chat_groq_model()
        agent = create_react_agent(tools=tools_list, llm=llm, prompt=prompt_template)

        agent_executor = AgentExecutor(
            agent=agent, 
            tools=tools_list, 
            handle_parsing_errors=True, 
            verbose=True, 
            max_iterations=3
        )

        # Invoke the agent
        response = agent_executor.invoke({"input": problem, "language": language})

        # Debugging: Print response structure
        print("Raw Response:", response)

        # Ensure the response is processed correctly
        if isinstance(response, dict):
            return response.get("output", "No output key found in response.")
        elif isinstance(response, str):
            return response  # If it's a plain string, return it directly
        else:
            return "Unexpected response format."

    except Exception as e:
        return f"Error generating code: {str(e)}"


def generate_code_with_rag_agent(language, problem, vector_store):
    """
    Generate code using a LangChain agent, enhanced with RAG-based retrieval.

    Args:
        language (str): The programming language for the code.
        problem (str): The coding problem or task description.
        vector_store (object): The vector store instance for RAG retrieval.

    Returns:
        str: Retrieved relevant code snippets/documents and generated code.
    """
    try:
        # Define tools for the agent, including both retrieval and code generation
        tools_list = [
            tools.rag_retriever_tool(vector_store),  # Retrieves relevant coding documents
            tools.code_generator_tool()  # Generates code
        ]

        # Initialize the agent with a combined retrieval and generation prompt template
        prompt_template = prompts.code_generator_agent()
        llm = model.create_chat_groq_model()
        agent = create_react_agent(tools=tools_list, llm=llm, prompt=prompt_template)

        agent_executor = AgentExecutor(
            agent=agent, 
            tools=tools_list, 
            handle_parsing_errors=True, 
            verbose=True, 
            max_iterations=5  # Allow more iterations for retrieval + generation
        )

        # First, retrieve relevant documents using RAG
        retrieved_docs = tools.rag_retriever_tool(vector_store).func({"problem": problem})
        print("Retrieved Documents:", retrieved_docs)

        # Now generate code using retrieved context
        response = agent_executor.invoke({"input": retrieved_docs, "language": language})

        # Debugging: Print response structure
        print("Raw Response:", response)

        # Ensure the response is processed correctly
        if isinstance(response, dict):
            return response.get("output", "No output key found in response.")
        elif isinstance(response, str):
            return response  # If it's a plain string, return it directly
        else:
            return "Unexpected response format."

    except Exception as e:
        return f"Error generating code with RAG: {str(e)}"
