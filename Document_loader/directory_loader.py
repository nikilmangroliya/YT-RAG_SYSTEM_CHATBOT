from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
    #loader cls= class
)

docs = loader.lazy_load()

for document in docs:
   print(document.metadata)