file_path=r"C:\Users\PC\Downloads\RAG_proj_2\cat-facts.txt"

with open(file_path,'r', encoding='utf-8') as file:
    dataset=file.readlines()
    print(f'loaded {len(dataset)} entries')

print(dataset[0])

#Implement the vector database

import ollama

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'


#response=ollama.embed(model=EMBEDDING_MODEL,input='hello')
#print(response)

vector_DB=[]

def add_chunk_to_database(chunk):
    embedding=ollama.embed(model=EMBEDDING_MODEL,input=chunk)['embeddings'][0]
    vector_DB.append((chunk,embedding))

for i, chunk in enumerate(dataset):
    add_chunk_to_database(chunk)
    print(f'Added chunk {i+1}/{len(dataset)} to the database')

#Implement retrieval function
def cosine_similarity(a,b):
    dot_product=sum([x*y for x,y in zip(a,b)])
    norm_a=sum([x**2 for x in a])**0.5
    norm_b=sum([x**2 for x in b])**0.5
    return dot_product/(norm_a * norm_b)


def retrieve(query,top_n=3):
    embedding_query=ollama.embed(model=EMBEDDING_MODEL,input=query)['embeddings'][0]
    similarities=[]
    for chunk,emb in vector_DB:
        similarities.append((chunk,cosine_similarity(embedding_query,emb)))

    similarities.sort(key=lambda x:x[1],reverse=True)
    return similarities[0:top_n]

#Generation phase
input_query=input('Hello, what is your question today?')
retrieved_knowledge=retrieve(input_query)

print('Retrieved knowledge:')
for chunk,similarity in retrieved_knowledge:
    print(f' similarity:{similarity}, {chunk}')

content= '\n'.join([f' - {chunk}' for chunk, similarity in retrieved_knowledge])

instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{content}'''

stream=ollama.chat(model=LANGUAGE_MODEL,
            messages=[{'role':'system','content':instruction_prompt},
                      {'role':'user','content':input_query}
                      ],
            stream=True,)

print('Chatbot response:')
for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)

