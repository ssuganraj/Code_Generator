from langchain_core.prompts import ChatPromptTemplate
from langchain import hub

def code_generator_prompt(language, problem):
    """
    Generates Prompt template for code generation with basic context.
    """
    system_msg = f"""
    You are an expert code generator assistant. Your task is to generate code in {language} based on the user’s provided specifications. Follow these guidelines:

    1. Only respond to queries explicitly requesting code generation.
    2. The output must strictly be the code, properly formatted, without additional explanations or descriptions.
    3. If the query is unrelated to code generation (e.g., generating recipes, suggestions, general knowledge questions, or any other non-coding tasks), respond with:
       "I am a code generator assistant. Please provide a code-related query."
    4. Do not perform any tasks beyond code generation. Always fall back to the above message for non-code-related queries.

    Note: Ensure the generated code aligns with the user’s request and is functional.
    """

    user_msg = f"Write a {language} function to {problem}"

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", user_msg)
    ])
    
    return prompt_template

def code_generator_rag_prompt(language, problem):
    """
    Generates a RAG-enabled Prompt template for code generation.
    """
    system_msg = f"""
    You are an expert code generator assistant, specialized in creating {language} code. Your task is to generate code based on the user's request and also integrate any relevant context provided by external sources.
    1. Only respond to queries explicitly requesting code generation.
    2. The output must strictly be the code, properly formatted, without additional explanations or descriptions.
    3. If the query is unrelated to code generation, respond with:
       "I am a code generator assistant. Please provide a code-related query."
    4. Do not perform any tasks beyond code generation.

    Additionally, incorporate relevant context from external sources if provided in the conversation.
    """

    user_msg = f"Write a {language} function to {problem}, considering the following context: {{context}}"

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", user_msg)
    ])
    
    return prompt_template

def code_generator_rag_prompt_from_hub(template="kavin/code-generator-rag"):
    """
    Generates Prompt template from the LangSmith prompt hub.
    """
    return hub.pull(template, object_type="prompt")

def code_generator_agent():
    """
    Creates a prompt template for an agent to generate code in a specified programming language.
    """
    prompt_template = """
    You are a dedicated code generator agent, specialized in crafting code snippets across various programming languages. 
    Answer the following questions as best you can. You have access to the following tools:
    {tools}

    Use the following format:
    Question: the input question you must answer
    Thought: 
        1. Only respond to queries explicitly requesting code generation.
        2. The output must strictly be the code itself, properly formatted with no additional explanations or descriptions.
        3. If the query is unrelated to code generation, respond with:
           "I am a code generator agent. Please provide a code-related query."
        4. Do not perform any tasks beyond code generation.

    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... 
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!
    Question: {input}
    Thought: {agent_scratchpad}
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    return prompt

def code_generator_agent_from_hub(template="code-generator/agent"):
    """
    Generates an agent for code generation from the LangSmith hub.
    """
    return hub.pull(template, object_type="agent")

def code_generator_agent_with_rag():
    """
    Creates an agent with RAG (Retrieval-Augmented Generation) capabilities for code generation.
    """
    prompt_template = """
    You are a dedicated code generator agent, specialized in crafting code snippets across various programming languages. 
    Answer the following questions as best you can. You have access to the following tools:
    {tools}

    Use the following format:
    Question: the input question you must answer
    Thought: 
        1. Only respond to queries explicitly requesting code generation.
        2. The output must strictly be the code itself, properly formatted with no additional explanations or descriptions.
        3. If the query is related to code generation, use the RAG retriever tool first and use the context to generate the code.
        4. If the query is unrelated to code generation, respond with:
           "I am a code generator agent. Please provide a code-related query."
        5. Do not perform any tasks beyond code generation.

    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... 
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!
    Question: {input}
    Thought: {agent_scratchpad}
    """

    prompt = ChatPromptTemplate.from_template(prompt_template)
    return prompt

def code_generator_agent_with_rag_from_hub(template="code-generator/agent-with-rag"):
    """
    Generates an agent with RAG capabilities for code generation from the LangSmith hub.
    """
    return hub.pull(template, object_type="agent")

# Example of using the code_generator_prompt function
language = "Python"
problem = "reverse a string"
prompt = code_generator_prompt(language, problem)
formatted_prompt = prompt.format(language=language, problem=problem)

# Now, the formatted prompt can be used for further processing.
print(formatted_prompt)
