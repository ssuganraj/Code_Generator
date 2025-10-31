from langchain.agents import Tool
import chains
from vectordb import retrieve_from_chroma

def code_generator_tool():
    """
    Generate a tool that can create code snippets based on programming language and problem.

    Returns:
        Tool: A LangChain Tool object for code generation.
    """
    return Tool(
        name="Code Generator",
        func=lambda inputs: generate_code(inputs),
        description="Generates code snippets based on a given programming language and problem statement.",
    )

def rag_retriever_tool(vector):
    """
    Create a Tool for retrieving relevant coding resources using RAG.

    Args:
        vector (object): The vector store instance.

    Returns:
        Tool: A LangChain Tool object for RAG retrieval.
    """
    return Tool(
        name="Code RAG Retriever",
        func=lambda inputs: retrieve_code(inputs, vector),
        description="Retrieves relevant coding documents for a given problem using a vector store."
    )

def generate_code(inputs):
    print(f"Debug: Inputs received: {inputs}, Type: {type(inputs)}")  # Add this line
    # Rest of your code...

def retrieve_code(inputs, vector):
    """
    Validate the inputs and retrieve relevant code documents using RAG.

    Args:
        inputs (dict or str): A dictionary containing 'problem' key, or a JSON string.
        vector (object): The vector store instance.

    Returns:
        str: The relevant code documents.

    Raises:
        TypeError: If inputs is not a dictionary or does not contain 'problem'.
        ValueError: If vector is invalid or inputs is a string but cannot be parsed as JSON.
    """
    # If inputs is a string, try to parse it as JSON
    if isinstance(inputs, str):
        try:
            import json
            inputs = json.loads(inputs)  # Convert JSON string to dictionary
        except json.JSONDecodeError:
            raise ValueError("Input string is not valid JSON. Expected a dictionary with 'problem' key.")

    # Check if inputs is a dictionary
    if not isinstance(inputs, dict):
        raise TypeError(f"Expected 'inputs' to be a dictionary, but got {type(inputs)}")

    # Check if required 'problem' key is present
    if "problem" not in inputs:
        raise TypeError("Expected 'inputs' to contain key 'problem'.")

    # Check if the vector store is valid
    if vector is None:
        raise ValueError("The vector store is invalid or None.")

    # Retrieve the relevant documents using the vector store
    try:
        docs = retrieve_from_chroma(inputs["problem"], vectorstore=vector)
        return "\n\n".join(doc.page_content for doc in docs)
    except Exception as e:
        raise RuntimeError(f"An error occurred while retrieving documents: {str(e)}")