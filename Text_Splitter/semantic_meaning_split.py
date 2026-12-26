from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

splitter = SemanticChunker(
    GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=3,
)

text = """
Farmers spent the morning tending to the crops under a clear sky, enjoying the cool breeze and fresh scent of damp earth. 
The annual cricket tournament is scheduled to begin next week, drawing enthusiastic fans from across the country to cheer for their favorite teams.

Cybersecurity threats have become increasingly sophisticated, putting personal data and financial systems at constant risk. 
To defend against these attacks, organizations must implement strong encryption, regular security audits, and employee awareness programs.
"""

chunks = splitter.create_documents([text])
print(len(chunks))
print(chunks)