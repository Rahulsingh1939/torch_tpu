# RVC v2 Colab: train and infer

`RVC_Train_and_Infer.ipynb` is a standalone Google Colab notebook. It is not
related to torch_tpu and does not use TPUs.

- **Part 1 (GPU):** trains an RVC v2 voice model (40k or 48k, f0 guided, RMVPE)
  from 30 to 60 minutes of cleaned audio, then builds the FAISS index. Batch
  size, fp16 and TF32 use, and GPU caching are chosen from the detected GPU
  (T4 and larger). Checkpoints sync to Google Drive and training resumes after
  a disconnect.
- **Part 2 (GPU or CPU):** inference with pitch shift, index rate, protect, RMS
  mix, filter radius and resample controls, plus optional batch conversion.
  CPU runs in fp32.

Open it in Colab, select a GPU runtime, and run the cells in order. The
notebook has not been executed in this repository's CI. Use only voices you
have the right to clone.
