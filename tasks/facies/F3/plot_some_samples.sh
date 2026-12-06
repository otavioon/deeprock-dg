#!/bin/bash

python plot_dataset.py \
	--processed_dir processed/partition_method_test_predefined_val_last \
	--split train \
	--filenames 000 050 100 150 200 250 300 350 \
	--output_dir figures/selected_samples

python plot_dataset.py \
	--processed_dir processed/partition_method_test_predefined_val_last \
	--split val \
	--filenames 000 025 049 \
	--output_dir figures/selected_samples

python plot_dataset.py \
	--processed_dir processed/partition_method_test_predefined_val_last \
	--split test \
	--filenames 000 050 100 150 199 \
	--output_dir figures/selected_samples
