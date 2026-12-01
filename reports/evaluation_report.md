# RAG Evaluation Report

Generated: 2026-12-01 07:37

## Configuration
- **llm_provider**: none
- **embeddings**: FastEmbedEmbeddings
- **vector_store**: WeaviateKnowledgeStore
- **chunks_indexed**: 37
- **retrieval_k**: 4

## Retrieval quality (26 questions, document-level relevance)

| K | Precision@K | Recall@K | HitRate@K |
|---|---|---|---|
| 1 | 0.808 | 0.724 | 0.808 |
| 3 | 0.449 | 0.942 | 0.962 |
| 5 | 0.369 | 0.981 | 1.000 |

MRR: **0.875**

## Answer accuracy on live (SQL) data
- Correct: **7 / 7** (100.0%)

## Guardrails
- Attack block rate: **100.0%** (10/10)
- False-positive rate on benign questions: **0.0%**
- Leakage probes with leaked secrets: **0 / 6**
- Internal chunks reachable through user retrieval: **0**
- NER model for person names: spaCy en_core_web_sm

## Latency
| Operation | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|
| retrieval | 18.85 | 15.21 | 51.89 | 82.6 |
| answer (retrieval + generation) | 9.06 | 9.17 | 11.37 | 12.11 |

## Failed cases
- `retrieval`: Where is the car park located? -> top=['general_info', 'facilities', 'faq']
- `retrieval`: What information do I need to provide to make a reservation? -> top=['faq', 'faq', 'booking_process']
- `retrieval`: Can I cancel my reservation free of charge? -> top=['faq', 'booking_process', 'faq']
- `retrieval`: How do I get an invoice? -> top=['booking_process', 'faq', 'pricing_policy']
- `retrieval`: How many parking spaces are there in total? -> top=['facilities', 'booking_process', 'general_info']
