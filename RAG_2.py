file_path=r"C:\Users\PC\Downloads\RAG_proj_2\cat-facts.txt"

dataset=[]
with open(file_path,'r', encoding='utf-8') as file:
    dataset=file.readlines()
    print(f'loaded {len(dataset)} entries')

print(dataset[0])


