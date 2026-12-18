"""Pure-Python re-implementation of the saved Spark pipeline + Logistic Regression model.
No Spark/Java needed. Verified against Spark's saved features and predictions (see verify step)."""
import re, json, numpy as np, mmh3

STOPWORDS = set(["من","في","في","علي","علي","الي","الي","عن","مع","ان","ان","لا","ما","لم","لن","هل","قد","لقد","يا","ايها","ايتها","هذا","هذه","هؤلاء","ذلك","تلك","الذي","التي","الذين","اللي","هو","هي","هم","هن","انا","نحن","انت","انتم","ده","دي","دول","كده","عشان","علشان","بس","مش","مفيش","فيه","فيها","كان","كانت","كل","بعض","غير","بين","حتي","او","و","ف","ثم","لكن","كما","الله"])
NUM_FEATURES = 10000

def clean_text(t: str) -> str:
    t = re.sub(r"http\S+|www\.\S+|@\w+|#\w+", " ", t)
    t = re.sub(r"[\u0617-\u061A\u064B-\u0652\u0640]", "", t)
    t = re.sub(r"[أإآ]", "ا", t); t = t.replace("ة", "ه"); t = t.replace("ى", "ي")
    t = re.sub(r"[^\u0621-\u064A\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()

def tokens(clean: str):
    return [w for w in clean.lower().split(" ") if w != "" and w not in STOPWORDS]

def tf_vector(toks):
    v = np.zeros(NUM_FEATURES)
    for w in toks:
        v[mmh3.hash(w, 42, signed=True) % NUM_FEATURES] += 1.0   # Spark: nonNegativeMod(murmur3, n)
    return v

class Predictor:
    def __init__(self, path="data/model_params.npz", labels_path="data/labels.json"):
        p = np.load(path); self.idf, self.W, self.b = p["idf"], p["W"], p["b"]
        self.labels = json.load(open(labels_path, encoding="utf8"))
    def predict(self, text):
        c = clean_text(text); toks = tokens(c)
        if len(c.split()) < 2 or not toks:
            return None
        x = tf_vector(toks) * self.idf
        z = self.W @ x + self.b; z = z - z.max(); p = np.exp(z); p /= p.sum()
        return dict(clean=c, tokens=toks, probs=p, labels=self.labels, pred=self.labels[int(p.argmax())])
