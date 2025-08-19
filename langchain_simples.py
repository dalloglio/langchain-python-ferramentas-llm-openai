from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

lugar = "Balneário Camboriú, SC"
numero_de_dias = 3
numero_de_criancas = 1
atividade = "praia, conhecer os pratos típicos e tirar fotos"

modelo_do_prompt = PromptTemplate.from_template("""
    Crie um roteiro com excelente custo-benefício de viagem de {numero_de_dias} dias,
    para o {lugar}, para uma família com {numero_de_criancas} criança(s), 
    que gostam de {atividade}. Inclua o custo total estimado da viagem no final do roteiro.
    """)

prompt = modelo_do_prompt.format(
    lugar=lugar,
    numero_de_dias=numero_de_dias,
    numero_de_criancas=numero_de_criancas,
    atividade=atividade
)

llm = ChatOpenAI(model="gpt-5-nano")
resposta = llm.invoke(prompt)
print(resposta.content)
