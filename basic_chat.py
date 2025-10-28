# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: dlai_llms
#     language: python
#     name: python3
# ---

# %%
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

# %%
## The code in this cell is an attempt to work around the limitation in memory space
## of my current GPU (2.0G). This cell must got, and be executed, before loading the
## model.
import os
# Reduce fragmentation by limiting split size:
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:21,garbage_collection_threshold:0.6"
import torch
torch.cuda.empty_cache()


# %%
# assert torch.cuda.is_available(), "CUDA GPU not detected. Install CUDA or use CPU."

# %%
model_id = "facebook/blenderbot-400M-distill"

# %%
# This will download (or load from cache) both tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_id)
model     = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                # torch_dtype=torch.float16,   # load weights as fp16
                # device_map="auto"            # push layers onto CPU/GPU as needed
                )

# %%

# %%
# Create a text-generation (chat) pipeline
chat = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    # device_map="auto"            # push layers onto CPU/GPU as needed
)

# %%
prompt = "How do you say birthday in German"


# %%
out = chat(
    prompt,
    max_new_tokens=80,
    do_sample=True,
    top_p=0.9,
    temperature=0.8,
)

# %%
print(out[0]["generated_text"])
#print("Model device:", next(model.parameters()).device)

# %%
