import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv

# Importando as funções modulares do seu processor.py
from processor import (
    processar_arquivos_vector, 
    indexar_documentos, 
    get_vectorstore
)

# Import para a resposta final (Gemini)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Carrega variáveis de ambiente (.env)
load_dotenv()

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(page_title="Vector: Inteligência Documental", layout="wide")

# --- GESTÃO DE CREDENCIAIS (Prioridade 1: Sistema/.env) ---
def inicializar_api_key(provedor_escolhido):
    mapeamento_chaves = {
        "google": "GOOGLE_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
        "openai": "OPENAI_API_KEY"
    }
    
    env_var_name = mapeamento_chaves.get(provedor_escolhido)
    # Tenta ler do .env ou variáveis do SO
    key_no_sistema = os.getenv(env_var_name)

    if key_no_sistema:
        os.environ[env_var_name] = key_no_sistema
        return True
    
    # Se não houver no sistema, verifica o que o usuário digitou na sessão
    session_key = st.session_state.get(f"key_{provedor_escolhido}")
    if session_key:
        os.environ[env_var_name] = session_key
        return True
        
    return False

def save_uploaded_file(uploaded_file, category):
    """Salva o arquivo na pasta correta baseada na categoria escolhida."""
    path = Path(f"data/{category.lower()}")
    path.mkdir(parents=True, exist_ok=True)
    
    file_path = path / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path

# --- SIDEBAR (CONFIGURAÇÕES) ---
with st.sidebar:
    st.header("⚙️ Configurações do Vector")
    
    provedor = st.radio(
        "Provedor de IA:",
        ["google", "azure", "openai"],
        index=0,
        help="Selecione o motor de busca e embedding."
    )

    # Validação de Chave na UI
    tem_chave = inicializar_api_key(provedor)
    if not tem_chave:
        st.warning(f"⚠️ Chave do {provedor.upper()} não detectada no .env")
        user_key = st.text_input(f"Insira a chave do {provedor.upper()}:", type="password")
        if user_key:
            st.session_state[f"key_{provedor}"] = user_key
            st.rerun()
    else:
        st.success(f"✅ {provedor.upper()} Autenticado")

    categoria = st.selectbox(
        "Contexto de Conhecimento:",
        ["Mecânica", "Culinária"],
        help="Isso define o isolamento do banco de dados."
    )
    
    st.divider()
    
    st.subheader("📥 Alimentar Cérebro")
    uploaded_files = st.file_uploader(
        f"Arquivos para {categoria}", 
        type=["pdf", "docx", "xlsx", "pptx", "txt"], 
        accept_multiple_files=True
    )
    
    if st.button("Processar e Indexar no Vector", use_container_width=True):
        if not tem_chave:
            st.error("Chave de API necessária para indexar.")
        elif uploaded_files:
            with st.spinner(f"O Vector está absorvendo o conhecimento de {categoria}..."):
                for uploaded_file in uploaded_files:
                    save_uploaded_file(uploaded_file, categoria)
                
                documentos = processar_arquivos_vector(categoria)
                indexar_documentos(documentos, categoria, provider=provedor)
                
                st.success(f"Concluído! {len(documentos)} fragmentos indexados.")
                st.balloons()
        else:
            st.error("Selecione arquivos primeiro.")

    st.divider()
    
    # --- GERENCIADOR DE BASE DE CONHECIMENTO ---
    st.subheader("📂 Gerenciar Base")
    pasta_dados = Path(f"data/{categoria.lower()}")

    with st.expander(f"Arquivos em {categoria}"):
        if pasta_dados.exists():
            arquivos = list(pasta_dados.glob("*"))
            if arquivos:
                for arq in arquivos:
                    col1, col2 = st.columns([4, 1])
                    col1.caption(arq.name)
                    
                    # Botão para exclusão cirúrgica (Físico + Vetor)
                    if col2.button("❌", key=f"del_{arq.name}", help="Excluir arquivo e vetores"):
                        with st.spinner("Limpando vetores cirurgicamente..."):
                            try:
                                vdb = get_vectorstore(categoria, provider=provedor)
                                
                                # Cria as variações exatas de string, prevenindo colisão de substrings
                                caminho_quimera = f"data/{categoria.lower()}\\{arq.name}" # O padrão que você achou no DB
                                caminho_unix = f"data/{categoria.lower()}/{arq.name}"
                                caminho_win = f"data\\{categoria.lower()}\\{arq.name}"
                                
                                # Executa a exclusão APENAS se a string for 100% idêntica
                                vdb._collection.delete(where={"source": caminho_quimera})
                                vdb._collection.delete(where={"source": caminho_unix})
                                vdb._collection.delete(where={"source": caminho_win})
                                
                            except Exception as e:
                                st.warning(f"Erro ao limpar banco vetorial: {e}")
                        
                        # Deleta o arquivo físico do disco
                        arq.unlink() 
                        st.success(f"'{arq.name}' removido com segurança e precisão cirúrgica!")
                        st.rerun()
            else:
                st.info("Nenhum arquivo nesta categoria.")
        else:
            st.info("Pasta de dados ainda não existe.")

    st.divider()

    # Botão para limpar o histórico do chat
    if st.button("🗑️ Limpar Histórico do Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- ÁREA PRINCIPAL (CHAT) ---
st.title(f"🤖 Vector Expert: {categoria}")
st.caption(f"Motor: {provedor.upper()} | Base: db/{provedor}/{categoria.lower()}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- LÓGICA DE RAG ---
if prompt := st.chat_input("Pergunte algo ao especialista..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not tem_chave:
            st.error("Configure a API Key na barra lateral para conversar.")
        else:
            with st.spinner("Analisando documentos..."):
                try:
                    # 1. Busca Contexto no ChromaDB
                    vdb = get_vectorstore(categoria, provider=provedor)
                    docs = vdb.similarity_search(prompt, k=3)
                    contexto_texto = "\n\n".join([d.page_content for d in docs])
                    
                    # 2. Resposta com o LLM configurado para a versão mais recente e estável do Gemini
                    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
                    
                    persona = "Engenheiro Mecânico" if categoria == "Mecânica" else "Chef de Cozinha"
                    template = ChatPromptTemplate.from_messages([
                        ("system", f"Você é um {persona} especializado. Use o contexto para responder de forma técnica e precisa. Se a resposta não estiver nos documentos, diga que a base de conhecimento não cobre este ponto."),
                        ("human", "CONTEXTO:\n{contexto}\n\nPERGUNTA: {pergunta}")
                    ])
                    
                    chain = template | llm
                    response = chain.invoke({"contexto": contexto_texto, "pergunta": prompt})
                    
                    # 3. Tratamento da resposta para evitar formatos em lista (JSON sujo)
                    resposta_limpa = response.content
                    if isinstance(resposta_limpa, list):
                        resposta_limpa = resposta_limpa[0].get("text", "")
                    
                    st.markdown(resposta_limpa)
                    
                    # 4. Exibindo fontes sem duplicações (usando set)
                    with st.expander("Fontes Consultadas"):
                        fontes_unicas = set([d.metadata.get('source', 'Arquivo local') for d in docs])
                        for fonte in fontes_unicas:
                            st.write(f"- {fonte}")
                    
                    # 5. Salvando a mensagem no histórico UMA ÚNICA VEZ
                    st.session_state.messages.append({"role": "assistant", "content": resposta_limpa})
                    
                except Exception as e:
                    st.error(f"Ocorreu um erro: {e}")