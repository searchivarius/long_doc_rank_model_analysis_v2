#!/bin/bash
set -e -o pipefail
for seed in 2 1 0 ; do
  for test_set in test2019 test2020 ; do
	  ./eval_mmarco_models_0shot.sh $seed msmarco_pass_v1 $test_set
	done
  for dataset in \
    wikipedia_beir_nq \
    beir_dbpedia_entity \
    beir_nfcorpus \
    beir_scidocs \
    beir_scifact \
    beir_trec_covid \
    beir_webis_touche2020_v2 \

  do
	  ./eval_mmarco_models_0shot.sh $seed $dataset queries_all
  done
done
