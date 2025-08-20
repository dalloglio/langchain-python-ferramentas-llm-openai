from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.chains import LLMChain, SimpleSequentialChain
from langchain.globals import set_debug
from langchain_core.pydantic_v1 import Field, BaseModel
from langchain_core.output_parsers import JsonOutputParser

set_debug(True)

class Destino(BaseModel):
    cidade = Field("cidade a ser visitada")
    motivo = Field("motivo pelo qual é interessante visitar a cidade")

parseador = JsonOutputParser(pydantic_object=Destino)

modelo_cidade = PromptTemplate(
    template="""
    Sugira uma cidade com excelente custo-benefício dado meu interesse por {interesse}.
    {formatacao_de_saida}
    """,
    input_variables=["interesse"],
    partial_variables={"formatacao_de_saida": parseador.get_format_instructions()}
    )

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
