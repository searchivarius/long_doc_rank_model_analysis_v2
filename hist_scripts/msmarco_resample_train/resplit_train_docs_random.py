#!/usr/bin/env python
import argparse
import os
from tqdm.auto import tqdm

from flexneuart.io.runs import read_run_dict, write_run_dict
from flexneuart.io.qrels import read_qrels_dict, write_qrels_dict
from flexneuart.io.train_data import read_datafiles, \
                                    DATA_DOCS, DATA_QUERY, QRELS, TEST_RUN, TRAIN_PAIRS, \
                                    DATA_TYPE_DOC, DATA_TYPE_QUERY, \
                                    read_pairs_dict, write_pairs_dict
from flexneuart.io.train_data import write_filtered_datafiles

import re
from random import seed, choice

def resplit_doc(doc_text):
    doc_text = doc_text.rstrip() # for older FlexNeuART versions only
    boundaries = [m.end() for m in re.finditer(r'\b', doc_text)]
    if not boundaries:
        return doc_text
    split_pos = choice(boundaries)
    doc_text_new = doc_text[split_pos:] + ' ' + doc_text[:split_pos]
    return doc_text_new


def main(args):

    queries_src, docs_src = read_datafiles([os.path.join(args.input_train_dir, file_name) for file_name in [DATA_DOCS, DATA_QUERY]])
    qrels_src = read_qrels_dict(os.path.join(args.input_train_dir, QRELS))
    train_pairs_src = read_pairs_dict(os.path.join(args.input_train_dir, TRAIN_PAIRS))
    test_run = read_run_dict(os.path.join(args.input_train_dir, TEST_RUN))

    docs_dst = {}

    seed(0)

    for did, doc_text in tqdm(docs_src.items()):
        doc_text_new = resplit_doc(doc_text)
        docs_dst[did] = doc_text_new

    os.makedirs(args.output_train_dir, exist_ok=True)

    with open(os.path.join(args.output_train_dir, DATA_DOCS), 'wt') as out_f:
        write_filtered_datafiles(out_f, docs_dst, DATA_TYPE_DOC, set(docs_dst))
    with open(os.path.join(args.output_train_dir, DATA_QUERY), 'wt') as out_f:
        write_filtered_datafiles(out_f, queries_src, DATA_TYPE_QUERY, set(queries_src))

    write_run_dict(test_run, os.path.join(args.output_train_dir, TEST_RUN))
    write_qrels_dict(qrels_src, os.path.join(args.output_train_dir, QRELS))

    write_pairs_dict(train_pairs_src, os.path.join(args.output_train_dir, TRAIN_PAIRS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Resample training data')
    
    parser.add_argument('--input_train_dir', required=True, help='Input training data directory')
    parser.add_argument('--output_train_dir', required=True, help='Output training data directory')

    main(parser.parse_args())
