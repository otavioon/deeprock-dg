#!/bin/bash

singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH="/tatu/unicamp_spfm/otavio.napoli/deeprock-dg" /tatu/unicamp_spfm/singularity/spfm.sif python -u check_status_fewshot.py