
from fastapi import FastAPI, BackgroundTasks, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from typing import List, Dict, Any
import feedparser
import httpx
import time
import threading
import uvicorn
from dsa.index import InvertedIndex, Ranker, SourceGraph
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import asyncio

# simple in-memory stores
ARTICLES = []  # list of dicts: {id, title, text, source, published}
NEXT_ID = 1

app = FastAPI(title="Real-Time News Assistant (demo)")
index = InvertedIndex()
ranker = Ranker()
graph = SourceGraph()
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = None
lock = threading.Lock()

# websocket manager
class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        self.active.remove(ws)

    async def broadcast(self, msg: str):
        for ws in list(self.active):
            try:
                await ws.send_text(msg)
            except:
                self.disconnect(ws)

mgr = ConnectionManager()

class RSSRequest(BaseModel):
    url: str

class AskRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/ingest/rss")
async def ingest_rss(req: RSSRequest, background_tasks: BackgroundTasks):
    """
    Ingest an RSS feed URL immediately and schedule periodic polling.
    """
    # immediate ingestion
    await _fetch_and_store_rss(req.url)

    # schedule periodic polling in background (simple: every 60s)
    background_tasks.add_task(_periodic_rss_fetch, req.url, 60)
    return {"status":"ok", "message":"started ingestion and scheduled polling"}

async def _fetch_and_store_rss(url: str):
    global NEXT_ID, tfidf_matrix
    feed = feedparser.parse(url)
    new_articles = []
    for entry in feed.entries[:10]:
        title = entry.get("title", "")
        summary = entry.get("summary", "")
        published = entry.get("published", "")
        source = url
        text = f"{title}. {summary}"
        # naive dedupe: title+source
        with lock:
            exists = any(a for a in ARTICLES if a["title"]==title and a["source"]==source)
            if exists:
                continue
            aid = NEXT_ID
            NEXT_ID += 1
            article = {"id": aid, "title": title, "text": text, "source": source, "published": published}
            ARTICLES.append(article)
            new_articles.append(article)
            index.add_document(aid, text)
            graph.add_edge(source, title)  # source -> article title
    if new_articles:
        # recompute tfidf (small scale)
        docs = [a["text"] for a in ARTICLES]
        if docs:
            tfidf_matrix = vectorizer.fit_transform(docs)
        # notify websockets
        await mgr.broadcast(f"new_articles:{len(new_articles)}")

async def _periodic_rss_fetch(url: str, interval_seconds: int):
    # background loop that polls the RSS feed
    while True:
        await _fetch_and_store_rss(url)
        await asyncio.sleep(interval_seconds)

@app.websocket("/ws/updates")
async def websocket_endpoint(ws: WebSocket):
    await mgr.connect(ws)
    try:
        while True:
            data = await ws.receive_text()  # we don't expect messages — keep alive
            await ws.send_text(f"echo: {data}")
    except WebSocketDisconnect:
        mgr.disconnect(ws)

@app.get("/search")
def search(q: str, top_k: int = 5):
    """
    Search the inverted index and return ranked articles.
    """
    doc_scores = index.search(q)  # dict docid->score
    # rank with custom ranker (combines TF-IDF cosine if vector available + doc frequency)
    ranked = ranker.rank(list(doc_scores.keys()), doc_scores, q, ARTICLES, vectorizer)
    results = []
    for docid, score in ranked[:top_k]:
        art = next(a for a in ARTICLES if a["id"]==docid)
        results.append({"id": docid, "title": art["title"], "score": float(score)})
    return {"query": q, "results": results}

@app.post("/ask")
def ask(req: AskRequest):
    """
    Simple RAG-style answer: retrieve top-k, concat contexts, then build a naive answer.
    (Replace the naive answer with an actual LLM call in production.)
    """
    doc_scores = index.search(req.query)
    ranked = ranker.rank(list(doc_scores.keys()), doc_scores, req.query, ARTICLES, vectorizer)
    top = ranked[: req.top_k]
    contexts = [next(a for a in ARTICLES if a["id"]==docid)["text"] for docid, _ in top]
    # naive "synthesis"
    answer = " | ".join([c[:300] for c in contexts])
    sources = [next(a for a in ARTICLES if a["id"]==docid)["source"] for docid, _ in top]
    # optional: call Java microservice for entity extraction
    # (sync call for demo)
    ext = _call_nlp_service(req.query)
    return {"query": req.query, "answer": answer, "sources": sources, "entities": ext}

def _call_nlp_service(text: str) -> Dict[str, Any]:
    # synchronous HTTP call to Java microservice
    try:
        import requests
        resp = requests.post("http://localhost:8081/nlp/extract", json={"text": text}, timeout=2)
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
