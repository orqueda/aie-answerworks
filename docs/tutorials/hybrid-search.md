# Hybrid search with a sample document set

Builds on [Your documents (RAG)](documents-rag.md). You will index a ready-made set of documents, search it three ways (by meaning, by keywords and both merged), see which ranking found each passage, ask a question in chat with the search mode you choose, and check the three modes against a list of questions with known answers. Everything runs on your machine: PostgreSQL, a local embedding model and a local chat model, and optionally a Milvus container; no provider key and no cloud service.

The documents come from a public sample repository that was written for another product. **Only its files are used, as plain data; nothing here calls that product or any of its services.**

## What the search modes do

| Mode | Ranks passages by | Good at | Weak at |
|---|---|---|---|
| `dense` (default) | Similarity of the question's embedding to each passage | Paraphrases and questions that share no words with the answer | Exact names, codes and numbers |
| `lexical` | The words of the question that occur in the passage (PostgreSQL full-text search) | Exact names, identifiers and rare words | Meaning; ordinary words are not weighed by how rare they are |
| `hybrid` | Both rankings merged by reciprocal rank fusion: a passage scores the sum of `weight / (60 + rank)` over the rankings that returned it | Mixed questions; one ranking covers for the other | Costs both searches |

Every hit says which rankings returned it in `matched_by`. Scores are only comparable inside one mode: cosine similarity for `dense`, a text rank for `lexical`, the fusion score for `hybrid`.

## 1. Get the sample documents

```bash
mkdir -p ~/workspace/dataset
git clone --depth 1 https://github.com/Azure-Samples/azure-search-openai-demo \
  ~/workspace/dataset/azure-search-openai-demo
ls ~/workspace/dataset/azure-search-openai-demo/data
```

The `data/` folder holds seven documents about a fictional company (an employee handbook, two near-identical health plan descriptions, a perks program, a role library, a company overview) and one report with charts. `evals/ground_truth.jsonl` has 50 questions with reference answers; each answer ends with the file and page it came from, for example `[PerksPlus.pdf#page=2]`. The repository is MIT licensed.

## 2. Prepare the system

Start from the first steps of the [whole-system tutorial](whole-system.md): the database, `make migrate` (it adds the full-text index used by `lexical` and `hybrid`), the first admin, and the private copy of the config in `/tmp/aw-config` that `ANSWERWORKS_CONFIG_DIR` points to. Then add a local embedding model:

```bash
ollama pull nomic-embed-text      # about 270 MB, 768-dimensional vectors
```

In the private copy, enable the `local` provider and give it a chat model you have pulled (here `qwen2.5:3b`):

```bash
python3 - <<'EOF'
import re
p = "/tmp/aw-config/providers.yaml"
s = open(p).read()
s = s.replace("    type: openai_compatible   # Ollama, vLLM, llama.cpp server, ...\n    enabled: false",
              "    type: openai_compatible   # Ollama, vLLM, llama.cpp server, ...\n    enabled: true")
s = s.replace("      - id: llama3.1\n        label: Llama 3.1 (local)",
              "      - id: qwen2.5:3b\n        label: Qwen 2.5 3B (local)")
s = s.replace("    default_model: llama3.1", "    default_model: qwen2.5:3b")
open(p, "w").write(s)

p = "/tmp/aw-config/rag.yaml"
s = open(p).read()
open(p, "w").write(s.replace("default_embedding: openai-small", "default_embedding: local-nomic"))
EOF
```

The `local-nomic` entry in `rag.yaml` carries two prefixes, `search_query: ` and `search_document: `. That model was trained to see them in front of questions and passages. The API puts them in front automatically: the document prefix is stored with each chunk (a change means indexing again), the query prefix is used only when searching.

To use a hosted embedding model instead, keep `default_embedding: openai-small`, set `OPENAI_API_KEY` in `.env` and skip the `ollama pull`; every later step is the same.

## 3. Index the documents as a shared corpus

Declare the folder as a corpus in the private config and ingest it:

```bash
cat > /tmp/aw-config/corpora.yaml <<'EOF'
corpora:
  - name: northwind
    description: Sample benefits documents
    source: { type: filesystem, path: ~/workspace/dataset/azure-search-openai-demo/data }
    public: true
EOF
sed -i "s#~/#$HOME/#" /tmp/aw-config/corpora.yaml

cd api && uv run python -m scripts.ingest --corpus northwind
# northwind: indexed 8 file(s) with local-nomic / recursive
```

The folder contains eight supported files (seven PDFs and one Markdown file, the sub-folders included). `public: true` lets every signed-in user, including the admin, search the corpus.

## 4. Search it three ways

```bash
login() {
  curl -s localhost:8000/auth/login -H 'Content-Type: application/json' \
    -d "{\"email\":\"$1\",\"password\":\"$2\"}" | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])'
}
TOKEN=$(login "$ADMIN_EMAIL" "$ADMIN_PASSWORD")

search() {   # search "question" mode
  curl -s localhost:8000/rag/search -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
    -d "{\"query\":\"$1\",\"mode\":\"$2\",\"top_k\":3}" |
  python3 -c 'import sys,json
for h in json.load(sys.stdin)["hits"]:
    print("%.4f  %s#%d  %s  %r" % (h["score"], h["filename"], h["chunk_index"], h["matched_by"], h["text"][:60]))'
}

for m in dense lexical hybrid; do echo "== $m"; search "PerksPlus" $m; done
```

A typical result (your scores differ with another model):

```text
== dense
0.7664  PerksPlus.pdf#1  ['dense']  'employees. With PerksPlus, employees have the opportunity to'
0.7158  PerksPlus.pdf#3  ['dense']  'These lessons provide employees with the opportunity to try '
0.7002  PerksPlus.pdf#2  ['dense']  '• Personal training sessions • Yoga and Pilates classes • Fi'
== lexical
0.0924  PerksPlus.pdf#1  ['lexical']  'employees. With PerksPlus, employees have the opportunity to'
0.0721  PerksPlus.pdf#0  ['lexical']  'PerksPlus Health and Wellness \nReimbursement Program for\nZav'
0.0704  PerksPlus.pdf#3  ['lexical']  'These lessons provide employees with the opportunity to try '
== hybrid
0.0328  PerksPlus.pdf#1  ['dense', 'lexical']  'employees. With PerksPlus, employees have the opportunity to'
0.0320  PerksPlus.pdf#3  ['dense', 'lexical']  'These lessons provide employees with the opportunity to try '
0.0318  PerksPlus.pdf#0  ['dense', 'lexical']  'PerksPlus Health and Wellness \nReimbursement Program for\nZav'
```

Look at what happened. The name is a word the keyword ranking can use, and it surfaced the title passage `#0`, which the dense ranking left out of its top three; the fusion pulled it into the hybrid results, and every hybrid hit was found by both rankings (`['dense', 'lexical']`).

Now a question that shares few words with its answer:

```bash
for m in dense lexical hybrid; do echo "== $m"; search "How much do I pay out of pocket when I see a specialist?" $m; done
```

The dense ranking goes straight to the passage that defines the out-of-pocket maximum. The keyword ranking returns passages about coordination of benefits and cost sharing, because it only counts matching words and treats "pay" and "plan" as seriously as a rare word. The hybrid list then favours passages that **both** rankings returned, and in one run it pushed the best dense passage (the out-of-pocket maximum) out of the top six, because the keyword ranking never returned it. That is the trade-off: **hybrid helps when both rankings are good and can hurt when one is noisy**. Try `"top_k":6` and raise `candidates`, or lower `lexical_weight`, and watch the order change (step 7).

Keyword ranking in PostgreSQL does not weigh a word by how rare it is across your documents, which is why common words can crowd out the rare ones. A search engine with a proper BM25 ranking weighs rare words more; step 7 switches the keyword ranking to Milvus and repeats the comparison.

Last, a question the documents cannot answer:

```bash
for m in dense lexical hybrid; do echo "== $m"; search "Which role requires Series 7 certification?" $m; done
```

Nothing in the documents mentions the certification. The dense ranking returns role descriptions (the right area, no answer), the keyword ranking returns unrelated passages that share the word "requires", and hybrid shows both. A real system answers "not found" here; see the limits at the end.

## 5. Ask a question with the mode you choose

```bash
curl -s localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"message":"What is the PerksPlus program?","use_rag":true,"retrieval_mode":"hybrid",
       "provider":"local","model":"qwen2.5:3b"}' |
python3 -c 'import sys,json
d=json.load(sys.stdin); print(d["answer"][:300],"...")
for c in d["citations"]: print(c["filename"], c["chunk_index"], c["matched_by"])'
```

`retrieval_mode` takes `dense`, `lexical` or `hybrid` (the server's setting when omitted). A `lexical` question is not embedded at all. In the web app, turn on **Answer from my documents**, open **Retrieval settings** and pick the **Search mode**; each passage in **Sources** then says whether the meaning, the keywords or both found it.

## 6. Check the modes against known answers

The sample repository's questions come with the file each answer was taken from. This script asks each question in the three modes and reports how often a passage from the right file is in the top five and how high it ranks on average (mean reciprocal rank, MRR). Save it as `/tmp/modes.py` and run it with `cd api && uv run python /tmp/modes.py`:

```python
import json, os, re, httpx

token = os.environ["TOKEN"]
rows = [json.loads(line) for line in open(os.path.expanduser(
    "~/workspace/dataset/azure-search-openai-demo/evals/ground_truth.jsonl"))]
client = httpx.Client(base_url="http://localhost:8000", timeout=120,
                      headers={"Authorization": f"Bearer {token}"})

for mode in ("dense", "lexical", "hybrid"):
    ranks = []
    for row in rows:
        gold = set(re.findall(r"\[([^\]#]+)#page=\d+\]", row["truth"]))
        hits = client.post("/rag/search", json={"query": row["question"], "mode": mode, "top_k": 5}).json()["hits"]
        files = [h["filename"] for h in hits]
        ranks.append(next((i + 1 for i, f in enumerate(files) if f in gold), None))
    found = sum(1 for r in ranks if r)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    print(f"{mode:8s} right file in top 5: {found}/{len(rows)}   MRR {mrr:.3f}")
```

```bash
export TOKEN
cd api && uv run python /tmp/modes.py
```

One run with the local embedding model gave:

```text
dense    right file in top 5: 50/50   MRR 0.912
lexical  right file in top 5: 50/50   MRR 0.831
hybrid   right file in top 5: 50/50   MRR 0.882
```

Read this carefully. The corpus has only a handful of files, so "the right file is in the top five" is almost always true and says little; the small gaps in MRR come from a few questions and, with 50 questions, are well inside the noise. What the check cannot say is whether the **passage** is right, because the labels name a file, not a passage. Judging passages needs labels at passage level and enough questions to tell methods apart. Use the script to see how the pieces fit together, not to pick a winner.

## 7. Use Milvus for the keyword ranking

The same endpoints can run on a Milvus server. It adds BM25 (rare words count for more, with stemming and stop words) for the keyword ranking; the dense ranking and the access rule are unchanged, and PostgreSQL still holds every chunk.

```bash
docker compose --profile milvus up -d milvus     # one container, data in a volume, port 19530 on localhost
export MILVUS_URI=http://localhost:19530
sed -i 's/^  type: pgvector/  type: milvus/' /tmp/aw-config/rag.yaml
grep -n -A1 '^vector_store' /tmp/aw-config/rag.yaml
```

Restart `make run-api` (it must see `MILVUS_URI` and the private config), then copy the chunks that are already in PostgreSQL into Milvus. The script can be run again at any time; it replaces rather than duplicates:

```bash
cd api && uv run python -m scripts.milvus_sync --prune
# answerworks_<hash>: 873 chunk(s) copied
# Removed 0 vector(s) that have no chunk in PostgreSQL.
```

The collection holds one index (this embedding model and splitter); documents indexed from now on go to PostgreSQL and Milvus together. Check that the API sees the server and repeat the searches:

```bash
curl -s localhost:8000/health/ready     # "vector_store": "ok" appears in the checks
for m in dense lexical hybrid; do echo "== $m"; search "How much do I pay out of pocket when I see a specialist?" $m; done
```

The dense results are the same as before (the same vectors and cosine similarity). The keyword results change: scores are BM25 scores, and passages that talk about "out-of-pocket costs" rank above the generic benefit-coordination text. Run the script of step 6 again; one run gave:

```text
dense    right file in top 5: 50/50   MRR 0.912
lexical  right file in top 5: 50/50   MRR 0.873
hybrid   right file in top 5: 50/50   MRR 0.925
```

Compared with the PostgreSQL keyword ranking (0.831 and 0.882), BM25 moved both the keyword and the hybrid numbers up, and hybrid is now ahead of dense. With 50 questions and file-level labels that is a hint, not a result: the differences are a few questions. Going back is one line (`type: pgvector`); nothing in PostgreSQL changed.

If the Milvus server is stopped, search answers 503 with a generic message, `/health/ready` reports `vector_store: unavailable`, and everything else keeps working.

## 8. Tune it

Defaults live in the `retrieval` block of `config/rag.yaml` (copy it to your private config to try values):

```yaml
retrieval:
  top_k: 5          # passages returned
  min_score: 0.0    # cosine threshold for the dense ranking only
  mode: dense       # dense, lexical or hybrid; a request can override it
  candidates: 20    # how many passages each ranking contributes before they are merged
  fusion:
    rrf_k: 60       # larger values flatten the difference between ranks
    dense_weight: 1.0
    lexical_weight: 1.0     # 0 makes hybrid follow the dense ranking only
```

Restart `make run-api` after a change. Try `lexical_weight: 0` and `dense_weight: 0` and see hybrid follow one ranking or the other, or `top_k` per request in `/rag/search`.

## What this does not tell you

- The documents are synthetic and easy: two files nearly repeat each other and the questions were generated from them, so they are lexically close to their answers. Real corpora are harder.
- The keyword ranking in steps 4 to 6 is the simple one built into PostgreSQL; step 7 shows BM25. Neither has been tuned.
- None of the three modes says "I do not know". An answer that should be refused still gets passages; abstention needs a score threshold or a model that is told to refuse, and measuring it needs questions that have no answer.
- Every mode searches only the index you pick (embedding model and splitter). Changing the model, the splitter or `document_prefix` means indexing the documents again.

## Clean up

Nothing tracked changed. Remove the private copy and, if you like, the corpus:

```bash
rm -rf /tmp/aw-config /tmp/modes.py
docker compose --profile milvus rm -sf milvus   # stops and removes only the Milvus container
docker volume ls | grep milvus-data             # the data volume stays until you remove it
# the corpus can be deleted from Admin -> Corpora, or: curl -X DELETE localhost:8000/corpora/<id> -H "Authorization: Bearer $TOKEN"
```
