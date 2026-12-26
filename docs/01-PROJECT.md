# 01 · Project Overview & Architecture

The ingestion command downloads a pinned dataset revision; preparation validates each split and selects reproducible subsets. The trainer tokenizes the prepared data and saves model, tokenizer and run settings. Inference loads only that artifact and exposes an HTTP API. Evaluation is separate and never trains a model. SageMaker uses the same trainer, with input, output and checkpoint paths mapped to `/opt/ml` locations.

Train truncates articles and targets to configured token limits; inference splits longer articles into token chunks and concatenates their summaries. This covers the source but can yield longer or repetitive output. Evaluation reports invalid examples skipped and chunk counts. For fair comparisons use the same data, input limit and generation options.
