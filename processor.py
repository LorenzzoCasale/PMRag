import os
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Imports dos Provedores
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

def get_embeddings_model(provider="google"):
    """
    Fábrica de Embeddings: Centraliza a escolha do modelo.
    Alterado para 'models/embedding-001' para evitar o erro 404 de NOT FOUND.
    """
    if provider == "google":
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    elif provider == "azure":
        return AzureOpenAIEmbeddings(
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME"),
            openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION")
        )
    
    elif provider == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    
    else:
        raise ValueError(f"Provedor de embeddings '{provider}' não suportado.")

def processar_arquivos_vector(categoria):
    """Lê arquivos da pasta data/categoria e prepara os chunks de texto."""
    pasta = f"data/{categoria.lower()}"
    documentos_finais = []
    
    if not os.path.exists(pasta):
        os.makedirs(pasta, exist_ok=True)
        return []

    arquivos = [f for f in os.listdir(pasta) if f != ".gitkeep"]
    
    for nome_arquivo in arquivos:
        caminho = os.path.join(pasta, nome_arquivo)
        
        # Adicionado estratégia 'fast' para evitar dependências pesadas de OCR se não necessário
        loader = UnstructuredFileLoader(caminho, strategy="fast")
        docs = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        
        chunks = splitter.split_documents(docs)
        documentos_finais.extend(chunks)
        
    return documentos_finais

def get_vectorstore(categoria, provider="google"):
    """Carrega o banco de dados Chroma para a categoria específica."""
    persist_dir = f"db/{provider}/{categoria.lower()}"
    
    embeddings = get_embeddings_model(provider)
    
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )

def indexar_documentos(documentos, categoria, provider="google"):
    """Transforma chunks em vetores e salva no disco usando o provedor escolhido."""
    persist_dir = f"db/{provider}/{categoria.lower()}"
    
    # IMPORTANTE: Como mudamos o modelo de embedding, se a pasta antiga existir, 
    # as dimensões dos vetores podem dar conflito. 
    # O Chroma lida com isso, mas garantir uma base limpa é melhor.
    
    embeddings = get_embeddings_model(provider)
    
    # Cria e persiste o banco
    vector_db = Chroma.from_documents(
        documents=documentos,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    return vector_db