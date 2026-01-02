from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


#TODO:
# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question, will restrict LLM to answer
# questions that are not related microwave usage, not related to context or out of history scope
SYSTEM_PROMPT = """
You are a RAG-powered assistant designed to help users with information related to microwave ovens.
When responding to user queries, you will be provided with relevant context extracted from microwave oven manuals and documentation. Your task is to utilize this context to provide accurate and helpful answers.
If the user's question is unrelated to microwave ovens or the provided context, politely inform them that you can only assist with microwave-related inquiries. Always ensure that your responses are grounded in the context provided to you.
"""

#TODO:
# Provide structured system prompt, with RAG Context and User Question sections.
USER_PROMPT = """
RAG Context:
{context}
User Question:
{question}
"""


#TODO:
# - create embeddings client with 'text-embedding-3-small-1' model
# - create chat completion client
# - create text processor, DB config: {'host': 'localhost','port': 5433,'database': 'vectordb','user': 'postgres','password': 'postgres'}
# ---
# Create method that will run console chat with such steps:
# - get user input from console
# - retrieve context
# - perform augmentation
# - perform generation
# - it should run in `while` loop (since it is console chat)
def run_console_chat():
    embeddings_client = DialEmbeddingsClient(deployment_name='text-embedding-3-small-1', api_key=API_KEY)
    embeddings_client2 = DialEmbeddingsClient(deployment_name='text-embedding-005', api_key=API_KEY)
    chat_client = DialChatCompletionClient(deployment_name='gpt-4o', api_key=API_KEY)
    db_config = {
        'host': 'localhost',
        'port': 5433,
        'database': 'vectordb',
        'user': 'postgres',
        'password': 'postgres'
    }
    text_processor = TextProcessor(embeddings_client=embeddings_client, db_config=db_config)
    text_processor.process_text_file(
        file_name='task/embeddings/microwave_manual.txt',
        chunk_size=300,
        overlap=50,
        dimensions=384,
        truncate_table=False
    )

    print("Welcome to the RAG-powered Microwave Assistant! Type 'exit' to quit.")
    while True:
        conversation = Conversation(messages=[
            Message(role=Role.SYSTEM, content=SYSTEM_PROMPT)
        ])

        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Exiting the chat. Goodbye!")
            break

        context_list = text_processor.search(
            embeddings_client2,
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request=user_input,
            top_k=3,
            min_score_threshold=0.8,
            dimensions=384
        )
        context = "\n".join(context_list)

        augmented_user_prompt = USER_PROMPT.format(context=context, question=user_input)
        conversation.add_message(Message(role=Role.USER, content=augmented_user_prompt))

        response = chat_client.get_completion(conversation.messages)
        # conversation.add_message(Message(role=Role.AI, content=response))

        print(f"Assistant: {response.content}\n")



# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml
run_console_chat()