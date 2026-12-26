from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

model = ChatGroq(model='qwen/qwen3.8-27b')

prompt = PromptTemplate(
    template='answer of following question \n {question} from following text \n {text}',
    input_variables=['question', 'text']
)

parser = StrOutputParser()

url = 'https://www.flipkart.com/truke-yoga-beat-open-ear-headset-30h-playtime-dual-pairing-14-2mm-drivers-5-4v-bluetooth/p/itm151068dcd0e95?pid=ACCHFPTTDYPWEGPK&lid=LSTACCHFPTTDYPWEGPKURQAPN&marketplace=FLIPKART&store=0pm%2Ffcn&srno=b_1_7&otracker=browse&fm=organic&iid=7fd45ea2-e761-449c-9d11-cfe741dd6730.ACCHFPTTDYPWEGPK.SEARCH&ppt=browse&ppn=browse&ssid=3iazxay8a80000001797419523022&ov_redirect=true&ov_redirect=true'

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser 
print (chain.invoke({'question' : 'what is product?', 'text':docs[0].page_content[:5000] }))
