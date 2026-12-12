"""TF-IDF feedback categorisation and optional transformer summary."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
EXAMPLES=[("I need to book a doctor appointment","appointment"),("Can I reschedule my clinic visit","appointment"),("I have a question about my invoice","billing"),("Why was I charged for this consultation","billing"),("I have a headache and fever","symptoms"),("I feel nauseous and have stomach pain","symptoms"),("Where can I find the clinic address","general"),("What are your opening hours","general")]
def classify_feedback(text):
    if not text or not text.strip(): return {"label":"unknown","confidence":0.0}
    vec=TfidfVectorizer(ngram_range=(1,2)); X=vec.fit_transform([a for a,b in EXAMPLES]); y=[b for a,b in EXAMPLES]
    clf=LogisticRegression(max_iter=500).fit(X,y); probs=clf.predict_proba(vec.transform([text]))[0]; i=probs.argmax()
    return {"label":clf.classes_[i],"confidence":float(probs[i])}
def transformer_summary(text,model_name="google/flan-t5-small"):
    try:
        from transformers import pipeline
        summarizer=pipeline("text2text-generation",model=model_name)
        prompt=("Explain this educational model output cautiously. Do not diagnose or recommend treatment. Text: "+text[:1200])
        return summarizer(prompt,max_new_tokens=120)[0]["generated_text"]
    except Exception as exc: return "Transformer unavailable; install transformers and ensure model access. "+str(exc)
