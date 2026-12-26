from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import gensim.downloader as api

app = FastAPI()

# Enable Live Server (HTML) to talk to Python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading pre-trained GloVe word embedding model into memory...")
# Downloads and loads pre-trained GloVe model (~128MB download on first run)
model = api.load("glove-wiki-gigaword-100") 
print("GloVe Model Loaded Successfully!")

@app.get("/similar/{word}")
def get_similar(word: str):
    word = word.lower()
    if word in model:
        results = model.most_similar(word, topn=10)
        return {"success": True, "results": results}
    return {"success": False, "message": f"'{word}' not found in vocabulary"}

@app.get("/analogy")
def get_analogy(pos: str, neg: str):
    try:
        pos_list = [w.strip().lower() for w in pos.split(",") if w.strip()]
        neg_list = [w.strip().lower() for w in neg.split(",") if w.strip()]
        
        # Calculate king - man + woman style analogies
        results = model.most_similar(positive=pos_list, negative=neg_list, topn=10)
        return {"success": True, "results": results}
    except Exception as e:
        return {"success": False, "message": str(e)}
