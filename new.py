import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables
load_dotenv()

# Get API token
api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not api_token:
    print("❌ Error: HUGGINGFACEHUB_API_TOKEN not found in environment variables.")
    print("Please create a .env file with your Hugging Face token:")
    print("HUGGINGFACEHUB_API_TOKEN=your_token_here")
    exit(1)

print("✓ API Token loaded successfully")

# Initialize Hugging Face model
try:
    llm = HuggingFaceEndpoint(
        repo_id="deepseek-ai/DeepSeek-V3.2-Exp",
        task="text-generation",
    
        temperature=0.7,
        huggingfacehub_api_token=api_token
    )
    print("✓ Model initialized successfully")
except Exception as e:
    print(f"❌ Error initializing model: {e}")
    exit(1)

# Wrap in LangChain chat interface
model = ChatHuggingFace(llm=llm)

# Add BUFFER MEMORY to maintain conversation history
chat_history = ChatMessageHistory()

# Create a prompt template with history placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Use the conversation history to provide contextual responses."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Create the chain that includes memory
chain = (
    {
        "history": lambda x: chat_history.messages,  # Pass conversation history
        "input": lambda x: x["input"]
    }
    | prompt
    | model
)

# Chat loop
print("🤖 ChatBot is ready! Type 'quit' to exit.")
print("💬 Memory is active - I'll remember our conversation!\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        print("🤖 Goodbye!")
        break

    try:
        # Generate response with memory context
        response = chain.invoke({"input": user_input})

        # Save conversation to buffer memory
        chat_history.add_user_message(user_input)
        chat_history.add_ai_message(response.content)

        print(f"AI: {response.content}")
        print(f"[Memory: {len(chat_history.messages)//2} exchanges stored]\n")
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Please check your internet connection and API token.")
        print("Please try again.\n")