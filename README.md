# MP2 Mini-RAG: Ask Your Documents

This project builds a small retrieval-augmented question-answering system over five Sherlock Holmes story summaries. It uses OpenAI to create embeddings and generate answers, and Qdrant to store and retrieve story chunks.

The corpus files are summaries written in our own words. They are not the original Conan Doyle prose.

## How the pipeline works

1. Read the `.txt` files in `corpus/`.
2. Split each story into chunks.
3. Create embeddings with OpenAI’s `text-embedding-3-small`.
4. Store the chunks and their story metadata in Qdrant.
5. For each question, retrieve candidate passages, rerank them, and generate an answer with citations.

The code uses the OpenAI and Qdrant libraries directly. It does not use LangChain or LlamaIndex. Reranking uses GPT-4o-mini; this implementation does not include the optional W9 hybrid-search and cross-encoder stretch.

## Project files

```text
project/
├── corpus/                         # Five Sherlock Holmes story summaries
├── data/
│   ├── predefined_questions.jsonl  # Two provided questions
│   └── learner_questions.jsonl     # Three learner-created questions
├── .env.example                    # Credential template
├── MP2_FAQ.md                      # Provided project FAQ
├── mp2_rag.py                      # RAG pipeline and command-line interface
├── mp2_reflection.md               # Four-section reflection
├── mp2_validation.txt              # Saved validation output
├── README.md                       # Project instructions
└── requirements.txt                # Python dependencies
```

Keep your real `.env` file private and out of Git and the submission archive. The `.venv/` and `__pycache__/` directories are local generated files and do not need to be submitted.

## Models and settings

| Setting | Value | Purpose |
|---|---|---|
| Chat model | `gpt-4o-mini` | Reranks passages and writes answers |
| Embedding model | `text-embedding-3-small` | Embeds story chunks and questions |
| Embedding size | 1536 | Vector size used by the embedding model |
| Chunk target | 500 characters | Keeps passages manageable for retrieval |
| Long-paragraph overlap | 80 characters | Preserves nearby context across chunks |
| Default answer `k` | 3 | Number of passages used to answer |
| Reranking pool | 15 candidates | Gives the reranker more passages to choose from |

Paragraphs are split at blank lines and packed into chunks up to the target size. A paragraph longer than 500 characters is split into windows with an 80-character overlap. Ordinary paragraphs packed together do not overlap. Each chunk stores its source filename, story title, section label, and text. The section label is `"Story summary"` for all chunks.

## Setup

These commands use Bash, as in Vocareum. From the project folder, create and activate a virtual environment, then install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If virtual-environment creation fails at the `ensurepip` step in Vocareum, use this workaround:

```bash
python3 -m venv --without-pip .venv
python3 -m pip --python .venv install -r requirements.txt
source .venv/bin/activate
```

Create `.env` using `.env.example` as a guide. Add your credentials using shell-compatible `export` lines:

```bash
export OPENAI_API_KEY=your_openai_api_key
export QDRANT_URL=https://your-qdrant-endpoint
export QDRANT_API_KEY=your_qdrant_api_key
```

Use the complete Qdrant endpoint shown in your account. Do not add real API keys to this README or `.env.example`.

For each new terminal, activate the environment and load the credentials:

```bash
source .venv/bin/activate
source .env
```

## Run the project

### Build or rebuild the Qdrant collection

```bash
python mp2_rag.py ingest
```

Ingestion loads the corpus, creates chunks, sets up the collection, creates embeddings, and uploads the chunks. If the collection already exists, setup deletes and recreates it. Run ingestion when you need to rebuild the index; doing so creates the embeddings again.

### Ask questions

```bash
python mp2_rag.py ask
```

Enter one question at a time. Press Enter on an empty line, or use Ctrl-C, to exit.

### Validate the questions

```bash
python mp2_rag.py validate | tee mp2_validation.txt
```

This runs the two predefined questions and the three questions in `data/learner_questions.jsonl`. The provided harness uses `k=3` and prints each question, its cited and expected story, matched expected facts, latency, and source-match totals. It does not print the full generated answer text.

## Retrieval and reranking

For each question, the program embeds the query and asks Qdrant for up to 15 candidate passages. GPT-4o-mini reranks those candidates. The answer step uses the top three. If the reranker returns invalid JSON, the code fills missing selections using Qdrant’s original ranking.

A normal question uses an embedding call, a GPT reranking call, and a GPT answer call. The answer instructions ask the model to use only the retrieved passages, answer each part, preserve specific details, and cite the story title and section.

The code handles blank questions, invalid `k` values, missing corpus text files, and invalid reranker JSON. OpenAI or Qdrant authentication and connection errors are shown by Python.

## Validation results

The saved `mp2_validation.txt` from the final-package check found the expected source for all five questions and matched 15 of 17 expected facts:

- Red-Headed League: 3/5 facts
- Speckled Band: 6/6 facts
- Each learner question: 2/2 facts
- Expected sources: 5/5
- Average latency: 4.50 seconds

A separate repeat run of the same package found 5/5 expected sources and matched 14/17 facts, with an average latency of 5.11 seconds. This shows that answer wording and response time varied between runs. The validator uses exact substring checks for expected facts, so the fact count is a diagnostic rather than a complete measure of answer quality.

Separate `k=4` and `k=5` checks were run on the Red-Headed League question. These were exploratory checks; the validation harness remains at `k=3`.

## Candidate-pool experiment

| Candidate pool | Answer `k` | Expected facts | Expected sources | Average latency |
|---:|---:|---:|---:|---:|
| 10 candidates | 3 | 14/17 | 5/5 | 4.13 seconds |
| 15 candidates, saved final-package run | 3 | 15/17 | 5/5 | 4.50 seconds |
| 15 candidates, repeat run | 3 | 14/17 | 5/5 | 5.11 seconds |
| 15 candidates, earlier run | 3 | 16/17 | 5/5 | 4.94 seconds |

These were separate runs, not a controlled benchmark. API and network response times can vary.

## Cost

Based on estimated API usage, total project spend—including embeddings, answer generation, and reranking—is expected to remain well within the assignment’s $0.05–$0.20 budget. The reranking portion for five calls was estimated at about $0.002; this was not measured separately.