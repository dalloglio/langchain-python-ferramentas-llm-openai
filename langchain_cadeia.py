from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain, SimpleSequentialChain
from langchain.globals import set_debug

set_debug(True)

modelo_cidade = ChatPromptTemplate.from_template("""
    Sugira uma cidade com excelente custo-benefício dado meu interesse por {interesse}.
    A sua saída deve ser somente o nome da cidade. Cidade: 
    """)

modelo_restaurante = ChatPromptTemplate.from_template("""
    Sugira um restaurante em {cidade} que sirva pratos típicos da região,
    que seja adequado para crianças e que tenha um bom custo-benefício.
    """)

modelo_cultural = ChatPromptTemplate.from_template("""
    Sugira uma atividade cultural interessante em {cidade} para a família,
    que seja adequada para crianças e que tenha um bom custo-benefício.
    """)

llm = ChatOpenAI(model="gpt-5-nano")

cadeia_cidade = LLMChain(llm=llm, prompt=modelo_cidade)
cadeia_restaurante = LLMChain(llm=llm, prompt=modelo_restaurante)
cadeia_cultural = LLMChain(llm=llm, prompt=modelo_cultural)

cadeia = SimpleSequentialChain(chains=[cadeia_cidade, cadeia_restaurante, cadeia_cultural], verbose=True)
resultado = cadeia.invoke("praias")
print(resultado)
