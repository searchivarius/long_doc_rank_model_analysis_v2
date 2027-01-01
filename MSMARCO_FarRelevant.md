# MS MARCO FarRelevant format description

The [Hugging Face release](https://huggingface.co/datasets/searchivarius-tech/msmarco_farrelevant) provides the collection, native registry resources, synthetic training export in CEDR format, and BM25 top-100 cached runs (`bm25_lucene_100`) for `dev_official` and `dev_official_sample1K`. See [REPRODUCTION.md](REPRODUCTION.md) for downloading data, live retrieval, run generation, and evaluation.

The original [collection archive](https://pub-31b207e206fc448aa58401dc893868ae.r2.dev/msmarco_synthetic_longdoc_2024-01-23.tar.bz2) and [relevant passage position map](https://pub-31b207e206fc448aa58401dc893868ae.r2.dev/msmarco_synthetic_longdoc_2024-01-23_gold_pass_map.tar) are also available.
Directory layout (explanation follows)
```
├── exper_desc
│   ├── bm25_lucene_test.json
│   └── lucene_conf.json
└── input_data
    ├── bitext
    │   ├── AnswerFields.jsonl.gz
    │   ├── QuestionFields.jsonl
    │   └── qrels.txt
    ├── dev_official
    │   ├── AnswerFields.jsonl.gz
    │   ├── QuestionFields.jsonl
    │   └── qrels.txt
    └── dev_official_sample1K
        ├── QuestionFields.jsonl
        └── qrels.txt -> ../dev_official/qrels.txt
```
The processed collection is divided into two parts:
1. training data: input_data/bitext
2. full testing data: input_data/dev_official
The paper, however, uses a 1K sample of dev_official, which is large enough.

Input data is JSONL format:
1. Queries are in QuestionFields.jsonl
2. Documents are in AnswerFields.jsonl.gz
3. Each line in a document/query file is a JSON entry with several "fields".
4. DOCNO denotes the identifier (query ID in a query file and document ID in a document file).
5. text_raw denotes the field with the original text, i.e., without tokenization or stop-word removal. 

TREC relevance (qrel) files are in the TREC qrel format: qrels.txt




The published Lucene index includes both `bitext` and `dev_official` document partitions. For HF-only evaluation, fetch passages from both splits and use the query IDs of the chosen evaluation split to filter judgments.
