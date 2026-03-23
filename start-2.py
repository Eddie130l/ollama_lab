import ollama

response = ollama.list()

#==chat example==
res = ollama.chat(
    model = "gemma3:12b",
    messages = [
        {"role": "user", "content": "why is the sky blue?"}
    ]

)

#print(res["message"]["content"])
#print(res)

res = ollama.chat(
    model = "gemma3:12b",
    messages = [
        {
            "role": "user",
            "content": "why the ocean so salty?(please answer as detail as you can)"
        }
    ],
    stream = True
)

#for chunk in res:
#    print(chunk["message"]["content"], end = "", flush = True)


#==== the ollama python library's api is designed around the ollama rest api====

#== generate example ==
res = ollama.generate(
    model="gemma3:12b",
    prompt="why is the sky blue?"
)

#show
#print(ollama.show("gemma3:12b"))

#create a new model with modelfile
modelfile = """
FROM gemma3:12b
SYSTEM you are very smart assistant who know everything about ocean and you can answer the question succinctly and informatively
PARAMETER temperature 0.1
"""

ollama.create(model="knowitall", modelfile = modelfile)

res = ollama.generate(model="knowitall", prompt="why is the ocean so salty?")
print(res["response"])