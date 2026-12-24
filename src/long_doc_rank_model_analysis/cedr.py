"""Read downloaded FlexNeuART CEDR validation exports without starting JNI."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluation import FAKE_DOC_ID


class CEDRCollection:
    def __init__(self, collection, *, query_file=None, doc_file=None, run_file=None, qrels_file=None):
        from flexneuart.io.train_data import DATA_QUERY, DATA_DOCS, TEST_RUN, QRELS

        directory = Path(collection).expanduser()
        self.query_file = Path(query_file or directory / DATA_QUERY).expanduser()
        self.doc_file = Path(doc_file or directory / DATA_DOCS).expanduser()
        self.run_file = Path(run_file or directory / TEST_RUN).expanduser()
        self.qrels_file = Path(qrels_file or directory / QRELS).expanduser()
        self.documents = {}

    def load(self, max_queries=None, depth=None, need_documents=False):
        from flexneuart.io.qrels import read_qrels_dict
        from flexneuart.io.runs import read_run_dict
        from flexneuart.io.train_data import read_datafiles
        from flexneuart.io import FileWrapper

        run = read_run_dict(str(self.run_file))
        qrels = read_qrels_dict(str(self.qrels_file))
        query_ids = list(run)[:max_queries]
        missing = set(query_ids).difference(qrels)
        if missing:
            raise ValueError(f"CEDR run queries missing judgments: {sorted(missing)[:5]}")
        run = {qid: dict([(did, score) for did, score in run[qid].items() if did != FAKE_DOC_ID][:depth]) for qid in query_ids}
        qrels = {qid: qrels[qid] for qid in query_ids}
        queries, _ = read_datafiles([self.query_file])
        queries = {qid: {"text_raw": queries[qid].rstrip("\r\n")} for qid in query_ids}

        if need_documents:
            # CEDR training exports can be several GB. Filter by the evaluation
            # candidate IDs before the standard reader materializes the data.
            candidate_ids = {did for docs in run.values() for did in docs}
            with TemporaryDirectory(prefix="cedr-test-") as directory:
                filtered = Path(directory) / "data_docs.tsv"
                with FileWrapper(str(self.doc_file)) as source, filtered.open("w", encoding="utf-8") as target:
                    for line in source:
                        fields = line.split("\t", 2)
                        if len(fields) == 3 and fields[1] in candidate_ids:
                            target.write(line)
                _, self.documents = read_datafiles([filtered])
            missing = candidate_ids.difference(self.documents)
            if missing:
                raise ValueError(f"CEDR candidates missing documents: {sorted(missing)[:5]}")
        return queries, qrels, run

    def document_text(self, doc_id):
        return self.documents[doc_id].rstrip("\r\n")
