# MP2 Reflection

## What worked

I built an end-to-end RAG pipeline using the OpenAI and Qdrant libraries directly. It loads five Sherlock Holmes story summaries, splits them into chunks, creates embeddings, stores them in Qdrant, retrieves passages, and generates answers with citations.

For the saved final-package validation run, the expected story appeared in the citation metadata for all five questions. The answers matched 15 of 17 expected facts. The Speckled Band answer named the swamp adder and matched all six expected facts. Qdrant retrieves up to 15 candidates, GPT-4o-mini reranks them, and the answer step uses the top three.

The Qdrant client warned that `recreate_collection()` is deprecated. I changed collection setup to check whether the collection exists, delete it if needed, and create it again. Ingestion therefore rebuilds the collection and creates the embeddings again.

## What didn’t work

In an initial retrieval check, the top eight passages did not include the swamp-adder passage. A later check with 20 passages found it at rank 10. Using a pool of 15 candidates gave the reranker a chance to put that passage in the final top three.

The Red-Headed League answer did not match every expected fact. Separate `k=4` and `k=5` checks both named John Clay, but neither included every expected detail.

Results varied between runs. The saved final-package validation matched 15/17 facts with an average latency of 4.50 seconds. A repeat run of the same package matched 14/17 and averaged 5.11 seconds. Both runs returned the expected source in the citation metadata for all five questions. A separate candidate-pool test with 10 candidates matched 14/17 facts and averaged 4.13 seconds.

## What I’d change

With more time, I would compare the GPT-based reranker with the optional W9 hybrid-search and cross-encoder approach. I would run both on the same questions several times and compare answer quality, latency, and token use. I would keep the provided validation setting at `k=3`.

## One surprise

I was surprised that the source matches stayed at 5/5 while the fact-match count changed between runs. The validator checks for exact phrases, so different but correct wording can change the count. This makes the fact count useful as a diagnostic, but it does not fully measure answer quality. Latency also varied between runs, so the small timing differences are not a controlled benchmark.

Based on estimated API usage, total project spend—including embeddings, answer generation, and reranking—is expected to stay within the assignment’s $0.05–$0.20 budget. The reranking portion for five calls was estimated at about $0.002; I did not measure it separately.